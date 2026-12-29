// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! What `--dense-bits 8` changes: the large matrices outside of the experts in INT8, and one matrix for the
//! two that a query goes through.

use anyhow::{Context, Result, bail};

use super::{rep_fp16, sharded};
use crate::gguf_dequant::{f16_to_f32, f32_to_f16};
use crate::pack_dsv41_layers::{
    PreparedRepEntry, PreparedShardedEntry, emit_rep_bytes, write_sharded_entries_parallel,
};
use crate::pack_qwen4::pack_qwen4_linear::{ShardedTensor, write_sharded_tensor};
use crate::quantize_int8::quantize_int8;
use crate::stream_writer::StreamingOnecwWriter;

pub(super) const DRAFT_HEAD: &str = "draft.head.weight";

/// The large matrices outside of the experts. The router stays as it is: it decides which experts run.
const DENSE: [&str; 16] = [
    ".self_attn.q_a_proj.weight",
    ".self_attn.kv_a_proj_with_mqa.weight",
    ".self_attn.q_b_proj.weight",
    ".self_attn.q_whole.weight",
    ".self_attn.out_gate.weight",
    ".self_attn.o_proj.weight",
    ".indexer.query.weight",
    ".mlp.expert_in.weight",
    ".mlp.expert_out.weight",
    ".gate_up_proj.weight",
    ".down_proj.weight",
    ".ngram.kv.weight",
    DRAFT_HEAD,
    "draft.fuse.proj.weight",
    "draft.correct.hidden.weight",
    "draft.correct.token.weight",
];

/// Whether a matrix goes into INT8: it is one of the large ones and has a shape that the kernels take.
pub(super) fn goes_in_int8(bits: u8, name: &str, shape: &[i64]) -> bool {
    let fits = matches!(shape, [rows, cols] if rows % 32 == 0 && cols % 128 == 0);
    bits == 8 && fits && DENSE.iter().any(|end| name.ends_with(end))
}

/// Codes and scales in place of a matrix in FP16.
pub(super) fn in_int8(e: PreparedShardedEntry) -> Result<[ShardedTensor; 2]> {
    let (rows, cols) = (e.shape[0] as usize, e.shape[1] as usize);
    let parts = e
        .per_rank
        .iter()
        .map(|p| quantize_int8(p, rows, cols))
        .collect::<Result<Vec<_>>>()?;
    let (codes, scales) = parts.into_iter().map(|q| (q.codes, q.scales)).unzip();
    let tensor = |end: &str, dtype, shape: [usize; 2], per_rank| ShardedTensor {
        canon: format!("{}_{end}", e.name),
        dtype,
        layout: "row_major",
        global_scale: 1.0,
        shape: vec![shape[0] as i64, shape[1] as i64],
        per_rank,
    };
    Ok([
        tensor("int8", "uint8", [rows, cols], codes),
        tensor("int8_scale", "fp16", [cols / 128, rows], scales),
    ])
}

/// What every rank holds, the large matrices in INT8 if asked for.
pub(super) fn emit_replicated(
    writers: &mut [StreamingOnecwWriter],
    entries: Vec<PreparedRepEntry>,
    bits: u8,
) -> Result<()> {
    for e in entries {
        let mut parts = vec![e];
        if goes_in_int8(bits, &parts[0].name, &parts[0].shape) {
            let e = parts.remove(0);
            let (rows, cols) = (e.shape[0] as usize, e.shape[1] as usize);
            let q = quantize_int8(&e.bytes, rows, cols)?;
            let name = |end: &str| format!("{}_{end}", e.name);
            parts.push(PreparedRepEntry {
                name: name("int8"),
                bytes: q.codes,
                dtype: "uint8",
                layout: "row_major",
                shape: e.shape,
            });
            parts.push(rep_fp16(
                name("int8_scale"),
                vec![cols / 128, rows],
                q.scales,
            ));
        }
        for e in parts {
            emit_rep_bytes(
                writers, &e.name, &e.bytes, e.dtype, e.layout, e.shape, false,
            )?;
        }
    }
    Ok(())
}

/// Every rank's part, the large matrices in INT8 if asked for.
pub(super) fn emit_sharded(
    writers: &mut [StreamingOnecwWriter],
    entries: Vec<PreparedShardedEntry>,
    bits: u8,
) -> Result<()> {
    let entries = if bits == 8 {
        join_queries(entries)?
    } else {
        entries
    };
    let (small, whole): (Vec<_>, Vec<_>) = entries
        .into_iter()
        .partition(|e| goes_in_int8(bits, &e.name, &e.shape));
    write_sharded_entries_parallel(writers, &whole, false)?;
    for e in small {
        for t in in_int8(e)? {
            write_sharded_tensor(writers, &t)?;
        }
    }
    Ok(())
}

/// Heads that are joined at the same time.
const MOST_JOINS: usize = 16;

/// A head's query is a product of the latent with `q_b_proj`, of which `w_uk` then takes the part without a
/// rotation to the width of the cache. This puts one matrix in the place of both: for every head the rows of
/// the cache's width, then those with a rotation, first the first numbers of all pairs and then the second.
fn join_queries(entries: Vec<PreparedShardedEntry>) -> Result<Vec<PreparedShardedEntry>> {
    let (keys, mut others): (Vec<_>, Vec<_>) = entries
        .into_iter()
        .partition(|e| e.name.ends_with(".w_uk.weight"));
    for k in keys {
        let name = k.name.replace(".w_uk.", ".q_b_proj.");
        let at = others.iter().position(|e| e.name == name);
        let q = others.remove(at.with_context(|| format!("no '{name}'"))?);
        others.push(join_layer(&name, k, q)?);
    }
    Ok(others)
}

fn join_layer(
    name: &str,
    k: PreparedShardedEntry,
    q: PreparedShardedEntry,
) -> Result<PreparedShardedEntry> {
    let ([heads, latent, nope], [rows, cols]) = (&k.shape[..], &q.shape[..]) else {
        bail!("'{name}' has shape {:?} for keys of {:?}", q.shape, k.shape);
    };
    let [heads, latent, nope] = [heads, latent, nope].map(|&d| d as usize);
    let (cols, per_head) = (*cols as usize, *rows as usize / heads);
    let rope = per_head - nope;
    let numbers = |b: &[u8]| -> Vec<f32> {
        let of = |b: &[u8]| f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        b.chunks_exact(2).map(of).collect()
    };
    let join = |k: &[f32], q: &[f32], out: &mut [u8]| {
        let mut sum = vec![0f32; cols];
        for (r, out) in out.chunks_exact_mut(cols * 2).enumerate() {
            if r < latent {
                sum.fill(0.0);
                for (d, line) in q.chunks_exact(cols).take(nope).enumerate() {
                    let by = k[r * nope + d];
                    sum.iter_mut().zip(line).for_each(|(s, x)| *s += by * x);
                }
            } else {
                let i = r - latent;
                let from = nope
                    + if i < rope / 2 {
                        2 * i
                    } else {
                        2 * i - rope + 1
                    };
                sum.copy_from_slice(&q[from * cols..][..cols]);
            }
            for (o, s) in out.chunks_exact_mut(2).zip(&sum) {
                o.copy_from_slice(&f32_to_f16(*s).to_le_bytes());
            }
        }
    };
    let of_head = (latent + rope) * cols * 2;
    // A head takes 100 million products, a layer has up to 64.
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let share = heads.div_ceil(cores.clamp(1, MOST_JOINS));
    let per_rank = k
        .per_rank
        .iter()
        .zip(&q.per_rank)
        .map(|(k, q)| {
            let (k, q) = (numbers(k), numbers(q));
            let mut out = vec![0u8; heads * of_head];
            std::thread::scope(|scope| {
                for ((out, k), q) in out
                    .chunks_mut(share * of_head)
                    .zip(k.chunks(share * latent * nope))
                    .zip(q.chunks(share * per_head * cols))
                {
                    let join = &join;
                    scope.spawn(move || {
                        for ((out, k), q) in out
                            .chunks_exact_mut(of_head)
                            .zip(k.chunks_exact(latent * nope))
                            .zip(q.chunks_exact(per_head * cols))
                        {
                            join(k, q, out);
                        }
                    });
                }
            });
            out
        })
        .collect();
    let shape = vec![heads * (latent + rope), cols];
    let name = name.replace(".q_b_proj.", ".q_whole.");
    Ok(sharded(name, shape, per_rank))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_joined_matrix_gives_what_the_two_gave() {
        // Two heads: 4 numbers that go to a width of 6, and 2 pairs with a rotation, from 3 inputs.
        let (heads, latent, nope, rope, cols) = (2, 6, 4, 4, 3);
        let bytes = |n: usize, f: &dyn Fn(usize) -> f32| -> Vec<u8> {
            (0..n)
                .flat_map(|i| f32_to_f16(f(i)).to_le_bytes())
                .collect()
        };
        let k = |i: usize| (i % 7) as f32 - 3.0;
        let q = |i: usize| (i % 5) as f32 * 0.5 - 1.0;
        // Layer `b` has twice the weights of layer `a` in the first of its matrices.
        let keys = |name: &str, by: f32| {
            let k = |i: usize| by * k(i);
            let numbers = bytes(heads * latent * nope, &k);
            sharded(name.into(), vec![heads, latent, nope], vec![numbers])
        };
        let queries = |name: &str| {
            let numbers = bytes(heads * (nope + rope) * cols, &q);
            sharded(
                name.into(),
                vec![heads * (nope + rope), cols],
                vec![numbers],
            )
        };
        let entries = vec![
            keys("a.w_uk.weight", 1.0),
            sharded("a.other".into(), vec![1], vec![vec![0, 0]]),
            queries("a.q_b_proj.weight"),
            queries("b.q_b_proj.weight"),
            keys("b.w_uk.weight", 2.0),
        ];
        let out = join_queries(entries).unwrap();
        assert_eq!(
            out.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            ["a.other", "a.q_whole.weight", "b.q_whole.weight"]
        );
        for (h, layer) in (0..heads).flat_map(|h| [(h, 1), (h, 2)]) {
            assert_eq!(out[layer].shape, [20, 3]);
            let got: Vec<f32> = out[layer].per_rank[0]
                .chunks_exact(2)
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect();
            let row_of_q = |r: usize, c: usize| q(((h * (nope + rope) + r) * cols) + c);
            for c in 0..cols {
                for l in 0..latent {
                    let want: f32 = (0..nope)
                        .map(|d| k((h * latent + l) * nope + d) * row_of_q(d, c))
                        .sum();
                    assert_eq!(got[(h * 10 + l) * cols + c], layer as f32 * want);
                }
                for (i, from) in [(0, 0), (1, 2), (2, 1), (3, 3)] {
                    assert_eq!(
                        got[(h * 10 + latent + i) * cols + c],
                        row_of_q(nope + from, c)
                    );
                }
            }
        }
    }
}
