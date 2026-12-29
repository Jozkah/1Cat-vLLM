// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The n-gram layers: for each token and layer, 16 rows of a table that is mapped from disk, picked by
//! hashes of the token with the one and the two before it. The rows are looked up while the step is
//! prepared; the layer projects them to a key for each stream and one value, and adds the value.

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_ops::host::fadvise_willneed;
use onecat_ops::mem::{self as ops_mem, MmapReadOnly};
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    DeviceBuffer, Event, OnecatNgramGateOffsetsDesc, OnecatStream, PinnedBuf, Session,
};
use onecat_plan::Hy4NgramConfig;
use onecat_vision::hy4_vit::HY4_IMAGE_TOKEN_ID;
use serde_json::Value;

use crate::StepInput;
use crate::qwen4_moe::ple_lock::{lock_table_when_warm, open_shared_table};

use super::short::As;
use super::weights::Ngram;
use super::{Hy4Rank, NGRAM_ROWS, at, at_mut};

/// Tokens whose rows one thread copies before it is worth starting another.
const TOKENS_PER_THREAD: usize = 64;
const MOST_THREADS: usize = 4;
/// A lookup that takes longer than this for a token reads from the disk. The next ones then ask for all
/// their rows at once before they copy the first.
const FROM_DISK: Duration = Duration::from_micros(200);
const ASK_AHEAD_STEPS: u32 = 256;

struct Table {
    file: Arc<(Arc<MmapReadOnly>, File)>,
    offset: usize,
    multipliers: Vec<u64>,
    /// First row and number of rows of every head's bucket.
    buckets: Vec<(u64, u64)>,
}

/// The tokens of a pass, sequence after sequence, and where they lie in the cache.
pub(super) struct Tokens<'a> {
    pub(super) ids: &'a [i32],
    pub(super) positions: &'a [i32],
    pub(super) slots: &'a [i32],
    /// First row of every sequence, and the number of rows.
    pub(super) starts: &'a [i32],
    pub(super) table: &'a [i32],
    pub(super) stride: usize,
}

impl<'a> Tokens<'a> {
    pub(super) fn of(input: &'a StepInput) -> Self {
        let rows = input.num_tokens as usize;
        Self {
            ids: &input.token_ids[..rows],
            positions: &input.positions,
            slots: &input.slot_mapping,
            starts: &input.query_start_loc[..=input.num_seqs as usize],
            table: &input.block_table,
            stride: input.max_blocks_per_seq as usize,
        }
    }
}

pub(super) struct NgramHost {
    layers: Vec<usize>,
    tables: Vec<Table>,
    heads_per_order: usize,
    row_bytes: usize,
    /// The hash's own numbering of the vocabulary, -1 for ids outside of it.
    map: Vec<i32>,
    pad: u64,
    /// The token in every slot of the cache, so that a sequence finds the ones before its next.
    seen: Vec<i32>,
    block: usize,
    rows: PinnedBuf<u8>,
    valid: PinnedBuf<i32>,
    d_rows: Vec<DeviceBuffer>,
    d_valid: DeviceBuffer,
    copied: Event,
    pending: bool,
    /// Steps left that ask for their rows ahead.
    ask_ahead: u32,
}

/// The rows of a token for one table, given the hash numbers of it and of the tokens before it.
fn row_ids(table: &Table, heads_per_order: usize, tokens: &[u64], out: &mut Vec<u64>) {
    let mut hash = tokens[0].wrapping_mul(table.multipliers[0]);
    for (order, token) in tokens.iter().enumerate().skip(1) {
        hash ^= token.wrapping_mul(table.multipliers[order]);
        let buckets = &table.buckets[(order - 1) * heads_per_order..][..heads_per_order];
        out.extend(buckets.iter().map(|(first, rows)| first + hash % rows));
    }
}

impl NgramHost {
    pub(super) fn open(
        sess: &Session,
        dir: &Path,
        cfg: &Hy4NgramConfig,
        max_tokens: usize,
        slots: usize,
        block: usize,
    ) -> Result<Self> {
        let raw = fs::read(dir.join("ngram.json"))
            .with_context(|| format!("no ngram.json in '{}'", dir.display()))?;
        let meta: Value = serde_json::from_slice(&raw)?;
        let row_bytes = cfg.row_dim * 2;
        let mut files: HashMap<PathBuf, Arc<(Arc<MmapReadOnly>, File)>> = HashMap::new();
        let mut tables = Vec::new();
        for (i, buckets) in cfg.buckets.iter().enumerate() {
            let m = &meta["layers"][i];
            let path = PathBuf::from(m["path"].as_str().context("ngram.json: no path")?);
            let file = match files.get(&path) {
                Some(f) => f.clone(),
                None => {
                    let table = open_shared_table(&path)?;
                    lock_table_when_warm(&path, &table);
                    let f = Arc::new((table, File::open(&path)?));
                    files.insert(path, f.clone());
                    f
                }
            };
            let offset = m["offset"].as_u64().context("ngram.json: no offset")? as usize;
            let multipliers: Vec<u64> = m["multipliers"]
                .as_array()
                .map(|v| v.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default();
            let mut first = 0u64;
            let buckets: Vec<(u64, u64)> = buckets
                .iter()
                .map(|&n| {
                    first += n as u64;
                    (first - n as u64, n as u64)
                })
                .collect();
            if multipliers.len() != cfg.order
                || buckets.len() != cfg.heads()
                || offset + first as usize * row_bytes > file.0.len()
            {
                bail!("ngram.json does not fit the config or the table of layer {i}");
            }
            tables.push(Table {
                file,
                offset,
                multipliers,
                buckets,
            });
        }
        if tables.len() != cfg.layers.len() {
            bail!(
                "{} tables for {} n-gram layers",
                tables.len(),
                cfg.layers.len()
            );
        }
        let map: Vec<i32> = fs::read(dir.join("ngram_tokens.i32"))?
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let pad = map.get(cfg.pad_id as usize).copied().unwrap_or(-1);
        let bytes = max_tokens * cfg.heads() * row_bytes;
        Ok(Self {
            layers: cfg.layers.clone(),
            heads_per_order: cfg.heads_per_order,
            row_bytes,
            map,
            pad: u64::try_from(pad).context("the pad token has no hash number")?,
            seen: vec![-1; slots],
            block,
            rows: PinnedBuf::zeroed(tables.len() * bytes)?,
            valid: PinnedBuf::zeroed(max_tokens)?,
            d_rows: (0..tables.len())
                .map(|_| Ok(sess.alloc_buffer(bytes)?))
                .collect::<Result<_>>()?,
            d_valid: sess.alloc_buffer(max_tokens * 4)?,
            tables,
            copied: Event::new(sess, false)?,
            pending: false,
            ask_ahead: ASK_AHEAD_STEPS,
        })
    }

    fn number(&self, token: i32) -> Option<u64> {
        let n = usize::try_from(token).ok().and_then(|t| self.map.get(t));
        n.and_then(|&n| u64::try_from(n).ok())
    }

    /// Hash numbers of every token of the step and of the `order - 1` before it, and whether the token
    /// has one itself. Keeps the step's tokens for the steps to come.
    fn numbers(&mut self, step: &Tokens, order: usize) -> (Vec<u64>, Vec<bool>) {
        let (rows, stride) = (step.ids.len(), step.stride);
        for (&slot, &token) in step.slots.iter().zip(step.ids) {
            if let Some(s) = usize::try_from(slot)
                .ok()
                .and_then(|s| self.seen.get_mut(s))
            {
                *s = token;
            }
        }
        let mut numbers = Vec::with_capacity(rows * order);
        let mut known = Vec::with_capacity(rows);
        for (seq, span) in step.starts.windows(2).enumerate() {
            let table = &step.table[seq * stride..][..stride];
            for i in span[0] as usize..span[1] as usize {
                let own = self.number(step.ids[i]);
                // A picture's tokens get nothing from the table, but count as words before the next ones.
                known.push(own.is_some() && step.ids[i] != HY4_IMAGE_TOKEN_ID);
                numbers.push(own.unwrap_or(self.pad));
                for back in 1..order {
                    let before = usize::try_from(step.positions[i])
                        .ok()
                        .and_then(|p| p.checked_sub(back))
                        .and_then(|p| Some((*table.get(p / self.block)?, p % self.block)))
                        .and_then(|(b, rest)| Some(usize::try_from(b).ok()? * self.block + rest))
                        .and_then(|slot| self.seen.get(slot))
                        .and_then(|&t| self.number(t));
                    numbers.push(before.unwrap_or(self.pad));
                }
            }
        }
        (numbers, known)
    }

    /// Looks up the rows of a step's tokens and sends them to the device. `padded`: the rows of the pass,
    /// of which the ones behind the step's tokens add nothing.
    pub(super) fn prepare(
        &mut self,
        step: &Tokens,
        padded: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pending {
            self.copied.sync()?;
        }
        let tokens = step.ids.len();
        let order = self.tables.first().map_or(1, |t| t.multipliers.len());
        let (numbers, known) = self.numbers(step, order);
        let valid = &mut self.valid.as_mut_slice()[..padded.max(tokens)];
        valid.fill(0);
        for (v, k) in valid.iter_mut().zip(&known) {
            *v = i32::from(*k);
        }
        let heads = self.heads_per_order * (order - 1);
        let of_token = heads * self.row_bytes;
        let of_table = self.rows.len() / self.tables.len().max(1);
        let (row_bytes, per_order) = (self.row_bytes, self.heads_per_order);
        let threads = tokens.div_ceil(TOKENS_PER_THREAD).clamp(1, MOST_THREADS);
        let share = tokens.div_ceil(threads).max(1);
        let in_ram = self.tables.iter().all(|t| t.file.0.is_locked());
        let (ask, started) = (self.ask_ahead > 0 && !in_ram, Instant::now());
        if ask {
            let mut ids = Vec::with_capacity(heads);
            for table in &self.tables {
                for n in numbers.chunks(order) {
                    ids.clear();
                    row_ids(table, per_order, n, &mut ids);
                    for id in &ids {
                        let at = table.offset + *id as usize * row_bytes;
                        fadvise_willneed(&table.file.1, at as i64, row_bytes as i64);
                    }
                }
            }
        }
        std::thread::scope(|scope| {
            for (table, out) in self
                .tables
                .iter()
                .zip(self.rows.as_mut_slice().chunks_mut(of_table))
            {
                let out = &mut out[..tokens * of_token];
                let parts = out
                    .chunks_mut(share * of_token)
                    .zip(numbers.chunks(share * order));
                for (out, numbers) in parts {
                    let mut work = move || {
                        let bytes = &table.file.0.as_slice()[table.offset..];
                        let mut ids = Vec::with_capacity(heads);
                        for (out, n) in out.chunks_mut(of_token).zip(numbers.chunks(order)) {
                            ids.clear();
                            row_ids(table, per_order, n, &mut ids);
                            for (out, id) in out.chunks_mut(row_bytes).zip(&ids) {
                                out.copy_from_slice(
                                    &bytes[*id as usize * row_bytes..][..row_bytes],
                                );
                            }
                        }
                    };
                    if threads > 1 {
                        scope.spawn(work);
                    } else {
                        work();
                    }
                }
            }
        });
        if started.elapsed() > FROM_DISK * tokens as u32 {
            self.ask_ahead = ASK_AHEAD_STEPS;
        } else {
            self.ask_ahead = self.ask_ahead.saturating_sub(1);
        }
        for (i, d) in self.d_rows.iter().enumerate() {
            let rows = &self.rows.as_slice()[i * of_table..][..tokens * of_token];
            ops_mem::memcpy_h2d_slice_async(at_mut(d, 0), rows, stream)?;
        }
        let valid = &self.valid.as_slice()[..padded.max(tokens)];
        ops_mem::memcpy_h2d_slice_async(at_mut(&self.d_valid, 0), valid, stream)?;
        self.copied.record(stream)?;
        self.pending = true;
        Ok(())
    }
}

impl Hy4Rank {
    pub(super) fn run_ngram(
        &self,
        sess: &Session,
        layer: usize,
        w: &Ngram,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let host = self.ngram.as_ref().context("no n-gram table")?;
        let slot = host.layers.iter().position(|&l| l == layer);
        let looked_up = &host.d_rows[slot.context("a layer without a table")?];
        let (s, n, streams) = (&self.s, &self.cfg.ngram, self.shape.streams);
        let hidden = self.shape.hidden as usize;
        for first in (0..rows as usize).step_by(NGRAM_ROWS) {
            let now = NGRAM_ROWS.min(rows as usize - first);
            let valid = at(&host.d_valid, first * 4);
            ops_mhc::ngram_embed_norm_rows_bf16(
                at(looked_up, first * n.heads() * host.row_bytes),
                w.heads,
                valid,
                at_mut(&s.ngram_rows, 0),
                now as i32,
                (n.heads() as i32, n.row_dim as i32),
                stream,
            )?;
            let kv = [(&w.kv, at_mut(&s.ngram_kv, 0), As::Fp16)];
            self.products(sess, at(&s.ngram_rows, 0), &kv, now as i32, stream)?;
            ops_mhc::ngram_embed_gate_offsets_fp32(
                &OnecatNgramGateOffsetsDesc {
                    kv_fp16: s.ngram_kv.as_ptr(),
                    kv_bias_fp32: w.kv_bias.as_typed_ptr::<f32>(),
                    gate_w_fp32: w.gate.as_typed_ptr::<f32>(),
                    value_w_fp32: w.value.as_typed_ptr::<f32>(),
                    offsets_fp32: w.offsets.as_typed_ptr::<f32>(),
                    valid: valid.as_typed_ptr::<i32>(),
                    hidden_inout_fp32: at_mut(&s.streams, first * streams * hidden * 4)
                        .as_typed_mut_ptr::<f32>(),
                    num_tokens: now as i32,
                    streams: streams as i32,
                    hidden: hidden as i32,
                },
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_follow_the_reference_hash() {
        let dir = std::env::temp_dir().join(format!("hy4_ngram_{}", std::process::id()));
        fs::write(&dir, [0u8; 64]).unwrap();
        let table = Table {
            file: Arc::new((
                Arc::new(MmapReadOnly::open_random(&dir).unwrap()),
                File::open(&dir).unwrap(),
            )),
            offset: 0,
            multipliers: vec![81_853_575_799_317, 39_690_085_502_883, 24_229_915_018_165],
            buckets: vec![(0, 101), (101, 103), (204, 107), (311, 109)],
        };
        let mut ids = Vec::new();
        row_ids(&table, 2, &[7, 11, 13], &mut ids);
        let _ = fs::remove_file(&dir);
        let two = (7u64 * 81_853_575_799_317) ^ (11 * 39_690_085_502_883);
        let three = two ^ (13 * 24_229_915_018_165);
        assert_eq!(
            ids,
            [
                two % 101,
                101 + two % 103,
                204 + three % 107,
                311 + three % 109
            ]
        );
    }
}
