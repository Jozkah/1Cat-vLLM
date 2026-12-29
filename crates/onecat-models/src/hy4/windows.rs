// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The layers with a window on the device: a block table of their own, in which a request has the same row for
//! as long as it runs, and for every token of a pass the row that it reads.

use anyhow::{Context, Result};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, OnecatStream, Session};

use crate::{MtpRoundInput, StepInput};

use super::window::WindowBlocks;
use super::{Cache, LATENT, ROPE, at, at_mut};

/// A drafted round: the slot of a request, its tokens before the round, and the slots that the engine
/// moves it to, one for each number of tokens that can be taken.
struct Round {
    slot: i32,
    before: usize,
    next: Vec<i32>,
}

pub(super) struct Windows {
    blocks: WindowBlocks,
    pub(super) table: DeviceBuffer,
    pub(super) rows: DeviceBuffer,
    /// Entries of a row of the table.
    pub(super) stride: usize,
    /// The row for tokens of nobody. Its block is there on every rank and is never read.
    idle: i32,
    pub(super) dummy_block: i32,
    pub(super) phys_dummy_block: i32,
    block: usize,
    ranks: usize,
    rank: usize,
    round: Vec<Round>,
    /// A request of the pass has tokens before it.
    pub(super) goes_on: bool,
    pub(super) snapshots: usize,
    /// Slots of running requests; the one behind them is nobody's, and then the snapshots follow.
    pub(super) running: usize,
}

pub(super) struct WindowSizes {
    pub(super) window: usize,
    pub(super) block: usize,
    pub(super) blocks: usize,
    pub(super) running: usize,
    pub(super) snapshots: usize,
    pub(super) requests: usize,
    pub(super) stride: usize,
    pub(super) step_rows: usize,
}

impl Windows {
    pub(super) fn new(
        sess: &Session,
        z: &WindowSizes,
        (ranks, rank): (usize, usize),
        stream: OnecatStream,
    ) -> Result<Self> {
        let requests = z.requests + 2;
        let slots = z.running + 1 + z.snapshots;
        let table = sess.alloc_zeroed((requests + 1) * z.stride * 4, stream)?;
        let dummy_block = z.blocks as i32;
        let nothing = vec![dummy_block; z.stride];
        let of_idle = at_mut(&table, requests * z.stride * 4);
        ops_mem::memcpy_h2d_slice_async(of_idle, &nothing, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(Self {
            blocks: WindowBlocks::new((z.window, z.block, ranks), z.blocks, slots, requests),
            table,
            rows: sess.alloc_zeroed(z.step_rows * 4, stream)?,
            stride: z.stride,
            idle: requests as i32,
            dummy_block,
            phys_dummy_block: z.blocks.div_ceil(ranks) as i32,
            block: z.block,
            ranks,
            rank,
            round: Vec::new(),
            goes_on: false,
            snapshots: z.snapshots,
            running: z.running,
        })
    }

    /// Blocks that every rank has room for, the one that is never read among them.
    pub(super) fn phys_blocks(&self) -> usize {
        self.phys_dummy_block as usize + 1
    }

    /// Room for the tokens that a pass writes, `(slot, first, end)` for every request, and the rows for them.
    /// The pass has `padded` tokens, of which the last ones can be nobody's.
    fn send(
        &mut self,
        caches: &[Cache],
        requests: &[(i32, usize, usize)],
        padded: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.goes_on = requests.iter().any(|r| r.1 > 0);
        let mut rows = Vec::with_capacity(padded);
        for &(slot, first, end) in requests {
            let row = if (0..self.running as i32).contains(&slot) {
                self.blocks.write(slot, first, end)? as i32
            } else {
                self.idle
            };
            rows.resize(rows.len() + (end - first), row);
        }
        rows.resize(rows.len().max(padded), self.idle);
        ops_mem::memcpy_h2d_slice_async(at_mut(&self.rows, 0), &rows, stream)?;
        let changes = std::mem::take(&mut self.blocks.changes);
        for &(from, to) in &changes.copies {
            if from as usize % self.ranks == self.rank {
                let (from, to) = (from as usize / self.ranks, to as usize / self.ranks);
                self.copy_block(caches, from, to, stream)?;
            }
        }
        let mut entries = changes.entries.as_slice();
        while let Some(&(row, place, _)) = entries.first() {
            let follows = |(i, e): (usize, &(usize, usize, i32))| (e.0, e.1) == (row, place + i);
            let n = entries
                .iter()
                .enumerate()
                .take_while(|&x| follows(x))
                .count();
            let run: Vec<i32> = entries[..n].iter().map(|e| e.2).collect();
            let to = at_mut(&self.table, (row * self.stride + place) * 4);
            ops_mem::memcpy_h2d_slice_async(to, &run, stream)?;
            entries = &entries[n..];
        }
        Ok(())
    }

    fn copy_block(
        &self,
        caches: &[Cache],
        from: usize,
        to: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        for c in caches.iter().filter(|c| c.index.is_none()) {
            let latent = LATENT as usize;
            for (buf, of_row) in [
                (&c.latent, latent),
                (&c.scales, latent / 64 * 4),
                (&c.rope, ROPE as usize * 2),
            ] {
                let bytes = self.block * of_row;
                let (from, to) = (at(buf, from * bytes), at_mut(buf, to * bytes));
                ops_mem::memcpy_d2d_async(to, from, bytes, stream)?;
            }
        }
        Ok(())
    }

    pub(super) fn send_step(
        &mut self,
        caches: &[Cache],
        input: &StepInput,
        padded: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        for &slot in &input.reset_state_slots {
            self.blocks.release(slot);
        }
        let mut requests = Vec::with_capacity(input.num_seqs as usize);
        for s in 0..input.num_seqs.max(0) as usize {
            let span = input
                .query_start_loc
                .get(s)
                .zip(input.query_start_loc.get(s + 1));
            let (first, end) = span.context("a pass without the bounds of its requests")?;
            let tokens = (end - first) as usize;
            let from = input
                .positions
                .get(*first as usize)
                .copied()
                .unwrap_or(0)
                .max(0) as usize;
            let slot = input.state_slots.get(s).copied().unwrap_or(-1);
            requests.push((slot, from, from + tokens));
        }
        self.send(caches, &requests, padded, stream)
    }

    /// The rows of a pass that is only recorded.
    pub(super) fn send_nobody(&mut self, padded: usize, stream: OnecatStream) -> Result<()> {
        self.send(&[], &[], padded, stream)
    }

    /// A round checks `width` tokens of every request.
    pub(super) fn send_round(
        &mut self,
        caches: &[Cache],
        round: &MtpRoundInput,
        (width, padded): (usize, usize),
        stream: OnecatStream,
    ) -> Result<()> {
        let n = round.num_seqs.max(0) as usize;
        let slot = |s: usize| round.state_slots.get(s).copied().unwrap_or(-1);
        let before = |s: usize| round.base_kv_lens.get(s).copied().unwrap_or(0).max(0) as usize;
        let requests: Vec<_> = (0..n)
            .map(|s| (slot(s), before(s), before(s) + width))
            .collect();
        self.send(caches, &requests, padded, stream)?;
        let mut next = round.out_state_slots.chunks(width);
        self.round = (0..n)
            .map(|s| Round {
                slot: slot(s),
                before: before(s),
                next: next.next().map(<[i32]>::to_vec).unwrap_or_default(),
            })
            .collect();
        Ok(())
    }

    /// The round took `taken(s) + 1` tokens of request `s`.
    pub(super) fn end_round(&mut self, taken: impl Fn(usize) -> usize) -> Result<()> {
        for (s, r) in std::mem::take(&mut self.round).into_iter().enumerate() {
            if self.blocks.row(r.slot).is_none() {
                continue;
            }
            self.blocks.cut(r.slot, r.before + taken(s) + 1)?;
            if let Some(&next) = r.next.get(taken(s)) {
                self.blocks.pass_on(r.slot, next)?;
            }
        }
        Ok(())
    }

    /// Who has what the engine calls `slot`: after a round in which every request ended, the engine goes by
    /// the slots that it would have moved them to, even if other passes come first.
    fn owner(&self, slot: i32) -> i32 {
        if self.blocks.row(slot).is_some() {
            return slot;
        }
        let round = self.round.iter().find(|r| r.next.contains(&slot));
        round.map_or(slot, |r| r.slot)
    }

    pub(super) fn release(&mut self, slots: &[i32]) {
        for &slot in slots {
            let owner = self.owner(slot);
            self.blocks.release(owner);
            self.round.retain(|r| r.slot != owner);
        }
    }

    pub(super) fn save(&mut self, from: i32, to: i32, tokens: Option<usize>) -> Result<()> {
        self.blocks.save(self.owner(from), to, tokens)
    }

    pub(super) fn restore(&mut self, from: i32, to: i32) -> Result<()> {
        self.blocks.restore(from, to)
    }
}
