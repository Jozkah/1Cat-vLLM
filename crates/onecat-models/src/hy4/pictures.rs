// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Pictures of a prompt: the encoder, whose files lie beside the text model's, and the rows that its tokens
//! take among the embedded words. Between two passes the buffers of a pass are free, so the encoder works
//! in two of them.

use std::path::Path;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::vision as ops_vision;
use onecat_ops::{Comm, DeviceBuffer, DevicePtr, OnecatStream, Session};
use onecat_vision::hy4_vit::Hy4VisionTower;
use onecat_weights::pack_muse_glimmer_vision::{muse_glimmer_vision_dir, vision_switched_on};
use onecat_weights::{LoadOptions, WeightArena};
use tracing::{info, warn};

use crate::VisionStepInput;
use crate::blocks::vision_bridge::{VisionCacheKey, VisionEmbedCache};

use super::{Hy4Rank, at, at_mut};

/// A directory for what the encoder made of every picture, to compare it with the reference.
const DUMP: &str = "ONECAT_HY4_VISION_DUMP";

pub(super) struct Pictures {
    _arena: WeightArena,
    tower: Hy4VisionTower,
    cache: VisionEmbedCache,
    /// Those that the next pass reads tokens of.
    next: Vec<VisionStepInput>,
    /// The rows of the pass that a picture's tokens go to.
    rows: DeviceBuffer,
}

/// Where a picture's tokens and the ends of its lines go: `rows` has them line after line, an end behind
/// each line of `a_line` tokens.
fn split(rows: &[i32], a_line: usize) -> (Vec<i32>, Vec<i32>) {
    let (mut tokens, mut ends) = (Vec::new(), Vec::new());
    for line in rows.chunks(a_line + 1) {
        let (line, end) = line.split_at(a_line.min(line.len()));
        tokens.extend_from_slice(line);
        ends.extend_from_slice(end);
    }
    (tokens, ends)
}

impl Pictures {
    /// The encoder, if its files are there and `ONECAT_VISION` does not switch it off. `room`: bytes of the
    /// two buffers that it may use.
    pub(super) fn load(
        sess: &Session,
        pack_dir: &Path,
        (rank, tp): (usize, usize),
        room: [usize; 2],
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let dir = muse_glimmer_vision_dir(pack_dir, tp);
        if !vision_switched_on() || !dir.join(format!("rank{rank}.1cw")).is_file() {
            if rank == 0 {
                info!(dir = %dir.display(), "Hy4 without its picture encoder");
            }
            return Ok(None);
        }
        let arena = WeightArena::load_rank(sess, None, &dir, rank, tp, &LoadOptions::default())?;
        let tower = Hy4VisionTower::from_arena(&arena, rank, tp, stream)?;
        let needs = tower.scratch_bytes();
        if needs[0] > room[0] || needs[1] > room[1] {
            if rank == 0 {
                warn!(
                    ?needs,
                    ?room,
                    "passes too short for the picture encoder, pictures are refused"
                );
            }
            return Ok(None);
        }
        let side = tower.meta.pos_side / tower.meta.merge_size;
        let rows = sess.alloc_buffer(side * side * 4)?;
        if rank == 0 {
            info!(
                weights_mib = arena.arena_bytes() >> 20,
                "Hy4 reads pictures"
            );
        }
        Ok(Some(Self {
            _arena: arena,
            tower,
            cache: VisionEmbedCache::default(),
            next: Vec::new(),
            rows,
        }))
    }
}

impl Hy4Rank {
    /// Keeps the pictures of the pass that is prepared.
    pub(super) fn show(&mut self, pictures: &[VisionStepInput]) -> Result<()> {
        match &mut self.pictures {
            Some(p) => {
                p.next.clear();
                p.next.extend_from_slice(pictures);
            }
            None if !pictures.is_empty() => bail!("this server runs without the picture encoder"),
            None => {}
        }
        Ok(())
    }

    /// Puts the pictures' tokens over the rows of their placeholders in `s.out`.
    pub(super) fn paint(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(p) = &mut self.pictures else {
            return Ok(());
        };
        let (s, hidden) = (&self.s, self.shape.hidden as usize);
        for picture in std::mem::take(&mut p.next) {
            if !picture.video_frames.is_empty() {
                bail!("Hy4 takes pictures here, no video");
            }
            let (lines, a_line) = p.tower.grid(&picture.image)?;
            let places = &picture.step_token_positions;
            if places.len() != lines * (a_line + 1) {
                bail!(
                    "{} rows for a picture of {lines} lines of {a_line} tokens",
                    places.len()
                );
            }
            if !places.iter().any(|r| (0..tokens).contains(r)) {
                continue;
            }
            let key = VisionCacheKey {
                content_hash: picture.content_hash,
                grid_thw: [1, lines as i32, a_line as i32],
            };
            let count = lines * a_line;
            let kept = p.cache.get(key).filter(|c| c.len() == count * hidden);
            if let Some(kept) = kept {
                ops_mem::memcpy_h2d_slice_async(at_mut(&s.streams, 0), kept, stream)?;
            } else {
                let started = std::time::Instant::now();
                let room = [&s.streams, &s.queries].map(|b| (at_mut(b, 0), b.len()));
                let (from, made) = p.tower.encode(sess, comm, room, &picture.image, stream)?;
                let mut host = vec![0u16; made * hidden];
                ops_mem::memcpy_d2h_slice_async(&mut host, from, stream)?;
                ops_mem::stream_sync(stream)?;
                if self.shape.dcp_rank == 0 {
                    let strange = host.iter().filter(|n| *n & 0x7C00 == 0x7C00).count();
                    info!(
                        lines,
                        a_line,
                        ms = started.elapsed().as_secs_f64() * 1e3,
                        strange,
                        "a picture was read"
                    );
                }
                if let (0, Some(dir)) = (self.shape.dcp_rank, std::env::var_os(DUMP)) {
                    let name = format!("{:016x}_{lines}x{a_line}.f16", picture.content_hash);
                    let bytes: Vec<u8> = host.iter().flat_map(|n| n.to_le_bytes()).collect();
                    std::fs::write(Path::new(&dir).join(name), bytes)?;
                }
                if host.len() * 2 <= p.cache.max_bytes() {
                    p.cache.insert(key, made, hidden, host);
                }
            }
            let (inside, ends) = split(places, a_line);
            let place = |from: DevicePtr, rows: &[i32]| -> Result<()> {
                p.rows.copy_from_host_slice(rows, stream)?;
                ops_vision::scatter_embed_fp16(
                    from,
                    at(&p.rows, 0),
                    at_mut(&s.out, 0),
                    rows.len() as i32,
                    tokens,
                    hidden as i32,
                    stream,
                )
            };
            place(at(&s.streams, 0), &inside)?;
            // One token, for every line that ends in this pass.
            for end in ends.iter().filter(|r| (0..tokens).contains(*r)) {
                let to = at_mut(&s.out, *end as usize * hidden * 2);
                ops_mem::memcpy_d2d_async(to, p.tower.line_end, hidden * 2, stream)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::split;

    #[test]
    fn every_line_of_a_picture_ends_with_a_token_of_its_own() {
        let (inside, ends) = split(&[4, 5, 6, 7, 8, 9, 10, 11, -1], 2);
        assert_eq!(inside, [4, 5, 7, 8, 10, 11]);
        assert_eq!(ends, [6, 9, -1]);
    }
}
