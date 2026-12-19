// SPDX-License-Identifier: Apache-2.0
//! Window snapshots taken after the fact: the tail `[tokens - W, tokens)` of a slot whose ring
//! has already moved on (an answer that just ended), copied before the slot is released.

use anyhow::Result;
use onecat_ops::OnecatStream;

use super::{SwaRingManager, copy_kv_blocks_d2d, live_tail_block_range, ring_tail_runs};

impl SwaRingManager {
    /// Ring of `slot`, or, when `slot` is an MTP candidate whose round was never synced (every
    /// row of it finished), the ring of that round's pre-round slot, which the verify wrote.
    fn ring_of(&self, slot: i32) -> Option<usize> {
        if slot < 0 || slot == self.dummy_state_slot {
            return None;
        }
        if let Some(r) = self.slot_to_ring.get(slot as usize).copied().flatten() {
            return Some(r);
        }
        self.last_mtp_slots
            .iter()
            .find(|(_, _, cands)| cands.contains(&slot))
            .and_then(|&(old, _, _)| self.slot_to_ring.get(old as usize).copied().flatten())
    }

    /// Copies, for each `(src_active, dst_prefix, tokens)`, the window tail ending at `tokens`
    /// into the snapshot slot. `tokens` is block aligned and at most one block plus one verify
    /// behind what the ring wrote, far inside the ring's slack.
    pub(crate) fn save_prefix_tails_at(
        &mut self,
        saves: &[(i32, i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.prefix_arena.is_none() {
            return Ok(());
        }
        for &(src_active, dst_prefix, tokens) in saves {
            let Some(p_idx) = self.prefix_slot_index(dst_prefix) else {
                continue;
            };
            let pgen = self.bump_gen();
            self.prefix_gen[p_idx] = pgen;
            self.prefix_valid[p_idx] = false;
            let Some(src_ring) = self.ring_of(src_active) else {
                tracing::warn!(src_active, dst_prefix, "SWA tail save: slot has no ring");
                continue;
            };
            let seq_len = tokens.max(0) as usize;
            let (start_blk, count) = live_tail_block_range(
                seq_len,
                self.max_swa_window,
                self.block_size,
                self.tail_blocks,
            )?;
            let runs = ring_tail_runs(
                src_ring * self.ring_blocks,
                self.ring_blocks,
                start_blk,
                count,
            );
            let dst_base = p_idx * self.tail_blocks;
            if let Some(ref prefix_arena) = self.prefix_arena {
                for (ring_phys, snap_off, len) in runs {
                    copy_kv_blocks_d2d(
                        &self.arena,
                        ring_phys,
                        prefix_arena,
                        dst_base + snap_off,
                        len,
                        stream,
                    )?;
                }
            }
            self.prefix_seq_len[p_idx] = seq_len;
            self.prefix_valid[p_idx] = true;
        }
        Ok(())
    }
}
