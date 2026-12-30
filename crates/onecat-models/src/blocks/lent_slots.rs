// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Hot KV slots at the end of a tiered pool whose memory the picture encoder borrows as its scratch.
//!
//! The encoder needs hundreds of MiB while it reads a picture and nothing in between. A hot slot is
//! only a copy of a page in host memory, so it can go at any time. The slots' memory has a second
//! address range (`Session::alias_pages`): before a picture is encoded the pool stops using them
//! (`TieredKvShared::lend`), and with the next step it has them back. Nothing is mapped, allocated or
//! freed while serving.

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, OnecatStream, Session, mem};

use super::{PagedKvArena, TieredKvShared};

/// Physical memory comes in pieces of this size.
const PIECE: usize = 2 << 20;

/// `count` slots from `first` on, in every layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LentSlots {
    pub first: usize,
    pub count: usize,
}

impl LentSlots {
    /// `wanted` bytes become slots behind the `hot` ones that a pool of `total` pages has anyway, and
    /// are lent: `(all slots, the lent ones)`. The pool never has fewer than before, but for the rest
    /// of a piece. `slot_bytes`: a slot in all layers, `page_bytes`: its keys in one. `None` when pages
    /// do not fill a piece evenly, when so many slots would hold the whole pool, or when fewer than
    /// `least` would stay while they are lent.
    pub fn behind(
        hot: usize,
        total: usize,
        layers: usize,
        (page_bytes, slot_bytes): (usize, usize),
        (wanted, least): (usize, usize),
    ) -> Option<(usize, Self)> {
        if [wanted, layers, page_bytes, slot_bytes].contains(&0)
            || !PIECE.is_multiple_of(page_bytes)
        {
            return None;
        }
        let each = PIECE / page_bytes;
        let pieces = wanted.div_ceil(2 * layers * PIECE);
        let all = hot + pieces * 2 * layers * PIECE / slot_bytes;
        let lent = Self {
            first: (all / each).checked_sub(pieces)? * each,
            count: pieces * each,
        };
        let stays = lent.first >= least.max(1) && lent.first + 2 * each > hot;
        (all < total && stays).then_some((all, lent))
    }

    /// Where the K and V buffers of a layer have to be cut.
    pub fn cuts(self, page_bytes: usize) -> [usize; 2] {
        [
            self.first * page_bytes,
            (self.first + self.count) * page_bytes,
        ]
    }

    /// The memory of the slots of all layers as one buffer. `None` when the arena is not in pieces.
    pub fn as_one(self, sess: &Session, arena: &PagedKvArena) -> Result<Option<DeviceBuffer>> {
        let [from, to] = self.cuts(arena.data_bytes_per_block);
        let parts: Vec<(&DeviceBuffer, usize, usize)> = arena
            .layers
            .iter()
            .flat_map(|l| [&l.k_cache, &l.v_cache])
            .map(|b| (b, from, to - from))
            .collect();
        Ok(sess.alias_pages(&parts)?)
    }
}

/// Zeroed GPU memory in pieces that begin at `cuts`, where the driver can.
pub(super) fn zeroed_in_pieces(
    sess: &Session,
    bytes: usize,
    cuts: &[usize],
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    if !cuts.is_empty()
        && let Some(b) = sess.alloc_paged(bytes, cuts)?
    {
        mem::memset_async(DeviceMutPtr::from_buf(&b), 0, b.len(), stream)?;
        return Ok(b);
    }
    Ok(sess.alloc_zeroed(bytes, stream)?)
}

impl TieredKvShared {
    /// Stops using the lent slots for what follows on `stream`, or takes them back. Their pages are
    /// in host memory too; what they held is forgotten when they are given away, not when they return.
    pub fn lend(&self, out: bool, stream: OnecatStream) -> Result<()> {
        let Some(lent) = self.lent else {
            return Ok(());
        };
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.lent_out == out {
            return Ok(());
        }
        st.lent_out = out;
        let boundary = if out { lent.first } else { self.hot_capacity };
        self.set_boundary(&mut st, boundary as i32, stream)?;
        if out {
            let slots = self.hot_capacity - lent.first;
            for dir in &self.dir_layers {
                mem::memset_async(
                    DeviceMutPtr::from_buf_offset(&dir.hot_tags, lent.first * 8),
                    0,
                    slots * 8,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Qwen 3.8 Flash-Next: 12 layers, 8 KiB of keys a page, 256 pages a piece.
    const PAGE: (usize, usize) = (8 << 10, 12 * (16_384 + 20));

    #[test]
    fn a_pool_lends_what_it_grows_by() {
        for hot in [6_096, 6_968, 14_904] {
            let (all, lent) = LentSlots::behind(hot, 120_000, 12, PAGE, (676 << 20, 512)).unwrap();
            assert_eq!(lent.count, 15 * 256);
            assert!(lent.count * 2 * 12 * PAGE.0 >= 676 << 20);
            assert!(
                (all - hot) * PAGE.1 <= 720 << 20,
                "no more memory than is lent"
            );
            assert!(lent.first + lent.count <= all);
            assert!(lent.first + 260 > hot, "{} of {hot} stay", lent.first);
            for cut in lent.cuts(PAGE.0) {
                assert_eq!(cut % PIECE, 0);
            }
        }
    }

    #[test]
    fn nothing_is_lent_without_a_use_for_it() {
        let behind = |total, page, wanted| LentSlots::behind(6_096, total, 12, page, (wanted, 512));
        assert_eq!(behind(9_000, PAGE, 676 << 20), None, "the whole pool fits");
        assert_eq!(behind(120_000, PAGE, 0), None);
        // Pages that do not fill a piece evenly.
        assert_eq!(behind(120_000, (12 << 10, PAGE.1), 676 << 20), None);
    }
    #[test]
    fn a_small_pool_keeps_the_slots_of_a_step() {
        let behind = |hot, least| LentSlots::behind(hot, 120_000, 12, PAGE, (676 << 20, least));
        // Fewer than two pieces of slots: the lent ones would begin with the first.
        for hot in [64, 200, 255] {
            assert_eq!(behind(hot, 0), None, "{hot} slots");
        }
        let (_, lent) = behind(6_096, 512).unwrap();
        assert_eq!(behind(6_096, lent.first), behind(6_096, 512));
        assert_eq!(behind(6_096, lent.first + 1), None);
    }
}
