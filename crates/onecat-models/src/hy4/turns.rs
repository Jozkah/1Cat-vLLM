// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which row of the rotation tables turns a token. Text stands on a line: the row of a token is its place
//! in the text, less what the pictures before it save. A picture's tokens stand in lines and columns. Their
//! rows are written behind those of the text for the step that they are read in.

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream, Session};
use onecat_vision::{VisionAdapterConfig, VisionArch};

use super::ngram::Tokens;
use super::{ROPE, at, at_mut};

/// Time, line and column.
type Stand = [i32; 3];

pub(super) struct Turns {
    book: Book,
    /// The rows of a step's tokens, then those of the first members of their pools.
    rows: DeviceBuffer,
    tokens: usize,
}

struct Book {
    /// Rows of the tables that belong to the text.
    text: usize,
    pool: usize,
    block: usize,
    /// Where the token in every slot of the cache stands.
    seen: Vec<Stand>,
}

/// A step's rows. `behind`: where the tokens stand whose rows come behind the text's, in their order.
#[derive(Debug, Default, PartialEq, Eq)]
struct Rows {
    own: Vec<i32>,
    first: Vec<i32>,
    behind: Vec<Stand>,
}

/// The numbers of a row: a cosine for every pair, then the sines. Time turns the pairs that no line and no
/// column takes; these have every third one, from the second and from the third on.
fn numbers(stand: Stand, theta: f64, [_, lines, columns]: [i32; 3]) -> Vec<f32> {
    let pairs = ROPE / 2;
    let angle = |pair: i32| {
        let of = match pair % 3 {
            1 if pair < 3 * lines => stand[1],
            2 if pair < 3 * columns => stand[2],
            _ => stand[0],
        };
        f64::from(of) * theta.powf(-f64::from(pair) / f64::from(pairs))
    };
    let cosines = (0..pairs).map(|p| angle(p).cos() as f32);
    cosines
        .chain((0..pairs).map(|p| angle(p).sin() as f32))
        .collect()
}

impl Book {
    fn row(&self, stand: Stand, behind: &mut Vec<Stand>) -> i32 {
        if stand[0] == stand[1] && stand[0] == stand[2] {
            return stand[0].clamp(0, self.text as i32 - 1);
        }
        behind.push(stand);
        (self.text + behind.len() - 1) as i32
    }

    /// `stands`: of every token of a step that reads a picture. `less`: what the pictures of each sequence
    /// save, empty when there are none.
    fn plan(&mut self, step: &Tokens, stands: Option<&[Stand]>, less: &[i32]) -> Rows {
        let mut rows = Rows::default();
        let back = self.pool - 1;
        for (seq, span) in step.starts.windows(2).enumerate() {
            let table = &step.table[seq * step.stride..][..step.stride];
            let less = less.get(seq).copied().unwrap_or(0);
            let (from, to) = (span[0] as usize, span[1] as usize);
            for i in from..to {
                let place = step.positions[i];
                let stand = stands
                    .and_then(|s| s.get(i).copied())
                    .unwrap_or([(place + less).max(0); 3]);
                let row = self.row(stand, &mut rows.behind);
                rows.own.push(row);
                let slot = step.slots.get(i).and_then(|&s| usize::try_from(s).ok());
                if let Some(s) = slot.and_then(|s| self.seen.get_mut(s)) {
                    *s = stand;
                }
                let place = usize::try_from(place).unwrap_or(0);
                if (place + 1) % self.pool != 0 {
                    rows.first.push(0);
                    continue;
                }
                rows.first.push(if i >= from + back {
                    rows.own[i - back]
                } else {
                    // The pool was begun in an earlier step.
                    let first = place - back;
                    let slot = table
                        .get(first / self.block)
                        .and_then(|&b| usize::try_from(b).ok())
                        .map(|b| b * self.block + first % self.block);
                    let stand = slot.and_then(|s| self.seen.get(s).copied());
                    self.row(stand.unwrap_or([first as i32; 3]), &mut rows.behind)
                });
            }
        }
        rows
    }
}

impl Turns {
    /// Rows behind the text's in tables for passes of `tokens`: one for every token, and one for every
    /// pool that a pass finds begun.
    pub(super) fn behind(tokens: usize) -> usize {
        2 * tokens
    }

    pub(super) fn new(
        sess: &Session,
        (text, tokens): (usize, usize),
        pool: usize,
        (blocks, block): (usize, usize),
        stream: OnecatStream,
    ) -> Result<Self> {
        Ok(Self {
            book: Book {
                text,
                pool,
                block,
                seen: vec![[0; 3]; blocks * block],
            },
            rows: sess.alloc_zeroed(2 * tokens * 4, stream)?,
            tokens,
        })
    }

    pub(super) fn of_tokens(&self) -> DevicePtr {
        at(&self.rows, 0)
    }

    pub(super) fn of_first_members(&self) -> DevicePtr {
        at(&self.rows, self.tokens * 4)
    }

    /// Rows of the tables.
    pub(super) fn all(&self) -> i32 {
        (self.book.text + Self::behind(self.tokens)) as i32
    }

    /// Sends the rows of a step's tokens, and to the `tables` (each with its theta) what the rows behind the
    /// text's hold.
    pub(super) fn send(
        &mut self,
        step: &Tokens,
        stands: Option<&[Stand]>,
        less: &[i32],
        tables: [(&DeviceBuffer, f64); 2],
        stream: OnecatStream,
    ) -> Result<()> {
        if stands.is_some_and(|s| s.len() < step.ids.len()) {
            bail!("a step with pictures does not say where all of its tokens stand");
        }
        let rows = self.book.plan(step, stands, less);
        if rows.own.len() > self.tokens || rows.behind.len() > Self::behind(self.tokens) {
            bail!("{} tokens in a step for {}", rows.own.len(), self.tokens);
        }
        if !rows.behind.is_empty() {
            let split = VisionAdapterConfig::for_arch(VisionArch::Hy4).mrope_section;
            for (table, theta) in tables {
                let of = |s: &Stand| numbers(*s, theta, split);
                let numbers: Vec<f32> = rows.behind.iter().flat_map(of).collect();
                let to = at_mut(table, self.book.text * ROPE as usize * 4);
                ops_mem::memcpy_h2d_slice_async(to, &numbers, stream)
                    .context("rows for a picture's tokens")?;
            }
        }
        ops_mem::memcpy_h2d_slice_async(at_mut(&self.rows, 0), &rows.own, stream)?;
        let first = at_mut(&self.rows, self.tokens * 4);
        ops_mem::memcpy_h2d_slice_async(first, &rows.first, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: usize = 100;

    fn book() -> Book {
        Book {
            text: TEXT,
            pool: 4,
            block: 8,
            seen: vec![[0; 3]; 80],
        }
    }

    /// A pass over the tokens `from..to` of one sequence whose blocks are 3, 1 and 2.
    fn pass(t: &mut Book, (from, to): (i32, i32), stands: Option<&[Stand]>, less: &[i32]) -> Rows {
        let table = [3, 1, 2];
        let positions: Vec<i32> = (from..to).collect();
        let slots: Vec<i32> = positions
            .iter()
            .map(|p| table[*p as usize / 8] * 8 + p % 8)
            .collect();
        let step = Tokens {
            ids: &vec![0; positions.len()],
            positions: &positions,
            slots: &slots,
            starts: &[0, to - from],
            table: &table,
            stride: 3,
        };
        t.plan(&step, stands, less)
    }

    #[test]
    fn text_has_the_row_of_its_place() {
        let rows = pass(&mut book(), (2, 9), None, &[]);
        assert_eq!(rows.own, [2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(rows.behind, Vec::<Stand>::new());
        // The pools 0..4 and 4..8 end in this pass, at the second and at the sixth token. The first began before
        // it, at a token that nobody told us of.
        assert_eq!(rows.first, [0, 0, 0, 0, 0, 4, 0]);
    }

    #[test]
    fn a_picture_stands_in_lines_and_text_goes_on_behind_its_longer_side() {
        // Two tokens of text, a picture of 2 lines with 2 tokens and their end, then text.
        let (all, less) = onecat_vision::build_mrope_3d_positions(12, &[(2, [1, 2, 3])]);
        assert_eq!((all[7], all[8], less), ([2, 3, 4], [5, 5, 5], -3));
        let mut t = book();
        let whole = pass(&mut t, (0, 12), Some(&all), &[]);
        // The picture's first token stands at 2, 2, 2 as a word would.
        assert_eq!(whole.own, [0, 1, 2, 100, 101, 102, 103, 104, 5, 6, 7, 8]);
        assert_eq!(whole.behind[0], [2, 2, 3]);
        assert_eq!(
            (whole.first[3], whole.first[7], whole.first[11]),
            (0, 101, 5)
        );

        // The same in two passes: the pool of the tokens 4 to 7 begins in the first.
        let mut t = book();
        pass(&mut t, (0, 6), Some(&all[..6]), &[]);
        let rest = pass(&mut t, (6, 12), Some(&all[6..]), &[]);
        assert_eq!(rest.own[..2], [100, 101]);
        assert_eq!(rest.behind, [all[6], all[7], all[4]]);
        assert_eq!(rest.first, [0, 102, 0, 0, 0, 5]);

        // Answers know only what the picture saved.
        let answer = pass(&mut t, (12, 13), None, &[less]);
        assert_eq!(answer.own, [9]);
    }

    #[test]
    fn lines_and_columns_turn_every_third_pair() {
        let split = VisionAdapterConfig::for_arch(VisionArch::Hy4).mrope_section;
        let word = numbers([7, 7, 7], 1e4, split);
        let angle = |pair: i32, of: f64| (of * 1e4f64.powf(-f64::from(pair) / 32.0)).cos() as f32;
        for pair in 0..32 {
            assert_eq!(word[pair as usize], angle(pair, 7.0));
        }
        let cell = numbers([7, 9, 12], 1e4, split);
        for pair in 0..32 {
            let of = match pair {
                30 | 31 => 7.0,
                p if p % 3 == 1 => 9.0,
                p if p % 3 == 2 => 12.0,
                _ => 7.0,
            };
            assert_eq!(cell[pair as usize], angle(pair, of), "pair {pair}");
        }
    }
}
