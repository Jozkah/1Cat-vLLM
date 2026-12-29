// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which blocks the layers with a window use. A request holds the blocks of its last tokens only, and the
//! snapshot of a prefix holds the same blocks, not a copy of them. Every rank keeps this account for itself:
//! they all see the same steps, so they come to the same blocks.

use std::collections::VecDeque;

use anyhow::{Context, Result, bail};
use onecat_plan::WINDOW_SLACK as SLACK;

/// What a state slot holds: blocks that follow each other, the first of them at place `first` of its context.
#[derive(Debug, Default)]
struct Hold {
    first: usize,
    blocks: VecDeque<i32>,
    tokens: usize,
    row: Option<usize>,
}

/// What the device has to be told before the next pass.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Changes {
    /// Entries of the block table: row, place in the row, block.
    pub(super) entries: Vec<(usize, usize, i32)>,
    /// Blocks that get the content of others.
    pub(super) copies: Vec<(i32, i32)>,
}

pub(super) struct WindowBlocks {
    block: usize,
    window: usize,
    /// Free blocks by the rank that they lie on. Blocks that follow each other lie on one rank after the other.
    free: Vec<Vec<i32>>,
    holders: Vec<u32>,
    slots: Vec<Hold>,
    free_rows: Vec<usize>,
    pub(super) changes: Changes,
}

impl WindowBlocks {
    pub(super) fn new(
        (window, block, ranks): (usize, usize, usize),
        blocks: usize,
        slots: usize,
        rows: usize,
    ) -> Self {
        let of_rank = |r: usize| (r as i32..blocks as i32).step_by(ranks).rev().collect();
        Self {
            block,
            window,
            free: (0..ranks).map(of_rank).collect(),
            holders: vec![0; blocks],
            slots: (0..slots).map(|_| Hold::default()).collect(),
            free_rows: (0..rows).rev().collect(),
            changes: Changes::default(),
        }
    }

    fn slot(&mut self, slot: i32) -> Result<&mut Hold> {
        let n = self.slots.len();
        usize::try_from(slot)
            .ok()
            .and_then(|s| self.slots.get_mut(s))
            .with_context(|| format!("state slot {slot} of {n}"))
    }

    fn take(&mut self, place: usize) -> Result<i32> {
        let rank = place % self.free.len();
        let b = self.free[rank]
            .pop()
            .context("no block left for a window")?;
        self.holders[b as usize] = 1;
        Ok(b)
    }

    fn give_back(&mut self, b: i32) {
        let n = &mut self.holders[b as usize];
        *n -= 1;
        if *n == 0 {
            let ranks = self.free.len();
            self.free[b as usize % ranks].push(b);
        }
    }

    /// The row of the block table that `slot` has.
    pub(super) fn row(&self, slot: i32) -> Option<usize> {
        let hold = usize::try_from(slot).ok().and_then(|s| self.slots.get(s))?;
        hold.row
    }

    /// Makes room for the tokens `from..to` of `slot`, which the next pass writes, and lets go of what none of
    /// them reads. Tokens from `from` on that were there before are written again.
    pub(super) fn write(&mut self, slot: i32, from: usize, to: usize) -> Result<usize> {
        let mut hold = std::mem::take(self.slot(slot)?);
        if from > hold.tokens || to < from {
            let had = hold.tokens;
            *self.slot(slot)? = hold;
            bail!("a pass writes tokens {from} to {to} of a request that has {had}");
        }
        let row = match hold.row {
            Some(row) => row,
            None => self.free_rows.pop().context("no row left for a window")?,
        };
        hold.row = Some(row);
        let read_from = from.saturating_sub(self.window - 1 + SLACK) / self.block;
        while hold.first < read_from {
            match hold.blocks.pop_front() {
                Some(b) => self.give_back(b),
                None => {
                    hold.first = read_from;
                    break;
                }
            }
            hold.first += 1;
        }
        // Blocks that a snapshot holds too stay as they are.
        for i in (from / self.block).saturating_sub(hold.first)..hold.blocks.len() {
            let (old, place) = (hold.blocks[i], hold.first + i);
            if self.holders[old as usize] < 2 {
                continue;
            }
            let new = self.take(place)?;
            if place * self.block < from {
                self.changes.copies.push((old, new));
            }
            self.give_back(old);
            hold.blocks[i] = new;
            self.changes.entries.push((row, place, new));
        }
        for place in hold.first + hold.blocks.len()..to.div_ceil(self.block) {
            let b = self.take(place)?;
            hold.blocks.push_back(b);
            self.changes.entries.push((row, place, b));
        }
        hold.tokens = to;
        *self.slot(slot)? = hold;
        Ok(row)
    }

    /// `slot` has `tokens` after all: the drafts behind them were not taken.
    pub(super) fn cut(&mut self, slot: i32, tokens: usize) -> Result<()> {
        let hold = self.slot(slot)?;
        hold.tokens = hold.tokens.min(tokens);
        Ok(())
    }

    /// `to` holds what a request that goes on after the first `tokens` of `from` reads.
    pub(super) fn save(&mut self, from: i32, to: i32, tokens: Option<usize>) -> Result<()> {
        self.release(to);
        let (block, window) = (self.block, self.window);
        let hold = self.slot(from)?;
        let tokens = tokens.unwrap_or(hold.tokens).min(hold.tokens);
        let (first, end) = (
            (tokens + 1).saturating_sub(window) / block,
            tokens.div_ceil(block),
        );
        if first < hold.first || end > hold.first + hold.blocks.len() {
            bail!(
                "a snapshot of {tokens} tokens needs blocks {first} to {end}, slot {from} has {} from {}",
                hold.blocks.len(),
                hold.first
            );
        }
        let blocks: VecDeque<i32> = hold
            .blocks
            .range(first - hold.first..end - hold.first)
            .copied()
            .collect();
        for &b in &blocks {
            self.holders[b as usize] += 1;
        }
        *self.slot(to)? = Hold {
            first,
            blocks,
            tokens,
            row: None,
        };
        Ok(())
    }

    /// `to` goes on from the snapshot `from`.
    pub(super) fn restore(&mut self, from: i32, to: i32) -> Result<()> {
        self.release(to);
        let hold = self.slot(from)?;
        let (first, blocks, tokens) = (hold.first, hold.blocks.clone(), hold.tokens);
        let row = self.free_rows.pop().context("no row left for a window")?;
        for (i, &b) in blocks.iter().enumerate() {
            self.holders[b as usize] += 1;
            self.changes.entries.push((row, first + i, b));
        }
        *self.slot(to)? = Hold {
            first,
            blocks,
            tokens,
            row: Some(row),
        };
        Ok(())
    }

    /// The request in `from` goes on in `to`.
    pub(super) fn pass_on(&mut self, from: i32, to: i32) -> Result<()> {
        if from != to {
            self.release(to);
            let hold = std::mem::take(self.slot(from)?);
            *self.slot(to)? = hold;
        }
        Ok(())
    }

    /// Lets go of all that `slot` holds. Slots that there are not are nobody's.
    pub(super) fn release(&mut self, slot: i32) {
        let Ok(hold) = self.slot(slot).map(std::mem::take) else {
            return;
        };
        self.free_rows.extend(hold.row);
        for b in hold.blocks {
            self.give_back(b);
        }
    }

    #[cfg(test)]
    fn free_blocks(&self) -> usize {
        self.free.iter().map(Vec::len).sum()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    const SHAPE: (usize, usize, usize) = (512, 16, 4);

    fn blocks_needed(sizes: (usize, usize, usize)) -> usize {
        let c = onecat_plan::Hy4Config {
            window: 512,
            ..Default::default()
        };
        c.window_blocks((16, 4), sizes)
    }

    /// The pool with a stand-in for the device: the token that every cached row holds.
    struct Device {
        pool: WindowBlocks,
        table: HashMap<(usize, usize), i32>,
        rows: HashMap<(i32, usize), i64>,
    }

    impl Device {
        fn new(requests: usize, step: usize, snapshots: usize) -> Self {
            let blocks = blocks_needed((requests, step, snapshots));
            Self {
                pool: WindowBlocks::new(SHAPE, blocks, requests * 3 + snapshots, requests),
                table: HashMap::new(),
                rows: HashMap::new(),
            }
        }

        /// A pass of the request `id` in `slot`: writes tokens `from..to` and checks all that they read.
        fn pass(&mut self, slot: i32, id: i64, from: usize, to: usize) {
            let row = self.pool.write(slot, from, to).unwrap();
            let changes = std::mem::take(&mut self.pool.changes);
            for (old, new) in changes.copies {
                assert_eq!(old % 4, new % 4, "a copy stays on its rank");
                for r in 0..16 {
                    if let Some(&t) = self.rows.get(&(old, r)) {
                        self.rows.insert((new, r), t);
                    }
                }
            }
            for (row, place, b) in changes.entries {
                assert_eq!(b as usize % 4, place % 4, "the ranks take turns");
                self.table.insert((row, place), b);
            }
            for t in from..to {
                self.rows.insert(
                    (self.table[&(row, t / 16)], t % 16),
                    id * 1_000_000 + t as i64,
                );
            }
            for t in from..to {
                for seen in (t + 1).saturating_sub(512)..=t {
                    let at = (self.table[&(row, seen / 16)], seen % 16);
                    assert_eq!(
                        self.rows[&at] % 1_000_000,
                        seen as i64,
                        "token {t} of {id} reads {seen}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_long_request_holds_its_window_only() {
        let mut d = Device::new(1, 4096, 0);
        let all = d.pool.free_blocks();
        d.pass(0, 1, 0, 4096);
        d.pass(0, 1, 4096, 8192);
        d.pass(0, 1, 8192, 9001);
        for t in 9001..9200 {
            d.pass(0, 1, t, t + 1);
        }
        assert!(
            all - d.pool.free_blocks() <= 40,
            "holds {}",
            all - d.pool.free_blocks()
        );
        d.pool.release(0);
        assert_eq!(d.pool.free_blocks(), all);
    }

    #[test]
    fn drafts_that_are_not_taken_are_written_over() {
        let mut d = Device::new(2, 64, 0);
        for id in 0..2 {
            for from in (0..1024).step_by(64) {
                d.pass(id, id.into(), from, from + 64);
            }
        }
        let mut len = 1024;
        for round in 0..60usize {
            // The request moves to another slot after each round, as the engine has it.
            let (slot, next) = (2 * (round as i32 % 2), 2 * ((round as i32 + 1) % 2));
            d.pass(slot, 0, len, len + 8);
            len += 1 + round % 8;
            d.pool.cut(slot, len).unwrap();
            d.pool.pass_on(slot, next).unwrap();
        }
        assert!(d.pool.row(1).is_some() && d.pool.row(2).is_none());
        d.pass(1, 1, 1024, 1032);
    }

    #[test]
    fn a_snapshot_keeps_its_tokens_while_requests_go_on_from_it() {
        let mut d = Device::new(2, 1024, 3);
        let all = d.pool.free_blocks();
        d.pass(0, 7, 0, 1000);
        d.pool.save(0, 6, None).unwrap();
        // The request itself goes on in the middle of a block, and so do two others from the snapshot.
        d.pass(0, 7, 1000, 1040);
        d.pool.restore(6, 1).unwrap();
        d.pass(1, 8, 1000, 1100);
        d.pool.release(0);
        d.pool.restore(6, 0).unwrap();
        d.pass(0, 9, 1000, 1003);
        for t in 1100..1700 {
            d.pass(1, 8, t, t + 1);
        }
        d.pool.save(1, 7, Some(1680)).unwrap();
        for s in [0, 1, 6, 7] {
            d.pool.release(s);
        }
        assert_eq!(d.pool.free_blocks(), all);
    }

    #[test]
    fn there_are_blocks_for_the_worst_case() {
        let (requests, snapshots) = (8, 16);
        let mut d = Device::new(requests, 4096, snapshots);
        // Every request long, every snapshot of a context of its own, and then a full pass.
        for s in 0..snapshots as i32 {
            let slot = s % requests as i32;
            d.pool.release(slot);
            for from in (0..2048).step_by(512) {
                d.pass(slot, s.into(), from, from + 512);
            }
            d.pool.save(slot, 24 + s, None).unwrap();
        }
        for r in 0..requests as i32 {
            d.pass(r, r.into(), 2048, 2560);
        }
        d.pass(0, 0, 2560, 2560 + 4096);
    }

    #[test]
    fn what_cannot_be_is_refused() {
        let mut pool = WindowBlocks::new(SHAPE, 64, 4, 1);
        assert!(pool.write(0, 5, 6).is_err(), "a gap");
        pool.write(0, 0, 600).unwrap();
        assert!(pool.write(1, 0, 1).is_err(), "one row only");
        assert!(pool.write(9, 0, 1).is_err(), "no such slot");
        pool.release(9);
        assert!(pool.save(0, 2, Some(3)).is_ok());
        assert!(pool.write(0, 600, 4000).is_err(), "not enough blocks");
    }
}
