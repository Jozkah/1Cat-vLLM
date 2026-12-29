// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Hy4.1-flash (`HYV4FlashForCausalLM`) into a `.1cw` file for each rank: attention, shared experts and
//! hyper-connections in FP16 (their large matrices in INT8 if asked for), routed experts in NVFP4. The
//! n-gram tables (127 GB) stay in the checkpoint: `ngram.json` says where their rows are.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_plan::ModelConfig;
use serde_json::{Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::pack_dsv41_layers::{
    PreparedRepEntry, PreparedShardedEntry, emit_rep_bytes, finalize_and_verify,
    prepare_rep_fp16_entry, prepare_rep_fp32_entry, write_sharded_entries_parallel,
};
use crate::pack_qwen4::pack_qwen4_linear::{ShardedTensor, write_sharded_tensor};
use crate::pack_qwen4::pack_qwen4_moe::{prepare_moe_or_dense_mlp, write_moe_payload_for_rank};
use crate::pack_qwen4_aux::{
    append_col_split_tp, packer_threads, parallel_bytes_to_fp16, row_slice_bytes,
    write_ranks_parallel,
};
use crate::quantize_int8::quantize_int8;
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_f32_raw, copy_support_files_with_compat,
};

#[derive(Debug, Clone)]
pub struct Hy4PackOptions {
    pub tp_size: usize,
    pub dedup_replicated: bool,
    pub skip_verify: bool,
    /// Bits of the large matrices that the checkpoint keeps in BF16. 8: INT8. Anything else leaves them
    /// in FP16.
    pub dense_bits: u8,
}

/// Rows and columns that the mixing kernels read: weights of the streams going into a block, weights of
/// its output, and a mix of the streams with each other, which this family does not have.
const MIX_ROWS: usize = 24;

/// The odd numbers that the layers with an n-gram table hash token ids with. The checkpoint does not hold
/// them: they are drawn from its `engram_seed` with numpy's generator, `default_rng(seed + 10007 * layer)`.
fn hash_multipliers(seed: i64, layer: usize) -> Option<[i64; 3]> {
    match (seed, layer) {
        (0, 1) => Some([81_853_575_799_317, 39_690_085_502_883, 24_229_915_018_165]),
        (0, 11) => Some([19_457_948_045_719, 44_729_556_510_419, 84_779_352_922_315]),
        (0, 21) => Some([72_974_230_057_307, 21_530_602_121_221, 55_998_057_243_097]),
        (0, 31) => Some([29_128_509_562_787, 16_745_155_128_523, 22_474_588_302_733]),
        _ => None,
    }
}

struct Source<'a> {
    store: &'a RawSafetensorsStore,
    cfg: &'a ModelConfig,
    tp: usize,
}

impl Source<'_> {
    fn fp16(&self, key: &str) -> Result<(Vec<u8>, Vec<usize>)> {
        let meta = self
            .store
            .meta(key)
            .with_context(|| format!("missing '{key}'"))?;
        let bytes = parallel_bytes_to_fp16(meta.dtype, &self.store.read_tensor(key)?)?;
        Ok((bytes, meta.shape.clone()))
    }

    fn fp32(&self, key: &str) -> Result<Vec<f32>> {
        let meta = self
            .store
            .meta(key)
            .with_context(|| format!("missing '{key}'"))?;
        let raw = bytes_to_f32_raw(meta.dtype, &self.store.read_tensor(key)?)?;
        Ok(raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    /// A linear layer whose outputs the ranks share out.
    fn by_rows(&self, key: &str, name: String) -> Result<PreparedShardedEntry> {
        let (bytes, shape) = self.fp16(key)?;
        let [rows, cols] = shape[..] else {
            bail!("'{key}' has shape {shape:?}")
        };
        if !rows.is_multiple_of(self.tp) {
            bail!("'{key}': {rows} rows for {} ranks", self.tp);
        }
        let local = rows / self.tp;
        let per_rank = (0..self.tp)
            .map(|r| Ok(row_slice_bytes(&bytes, &shape, 2, r * local, local)?.to_vec()))
            .collect::<Result<_>>()?;
        Ok(sharded(name, vec![local, cols], per_rank))
    }

    /// A linear layer whose inputs the ranks share out.
    fn by_cols(&self, key: &str, name: String) -> Result<PreparedShardedEntry> {
        let (bytes, shape) = self.fp16(key)?;
        let [rows, cols] = shape[..] else {
            bail!("'{key}' has shape {shape:?}")
        };
        let mut per_rank = vec![Vec::with_capacity(bytes.len() / self.tp); self.tp];
        append_col_split_tp(&bytes, rows, cols, 2, &mut per_rank)?;
        Ok(sharded(name, vec![rows, cols / self.tp], per_rank))
    }

    /// Gate and up projection of an MLP, a rank's rows of one behind its rows of the other.
    fn gate_up(&self, src: &str, name: String) -> Result<PreparedShardedEntry> {
        let gate = self.by_rows(&format!("{src}.gate_proj.weight"), String::new())?;
        let up = self.by_rows(&format!("{src}.up_proj.weight"), String::new())?;
        let shape = vec![2 * gate.shape[0] as usize, gate.shape[1] as usize];
        let both = gate.per_rank.into_iter().zip(up.per_rank);
        Ok(sharded(
            name,
            shape,
            both.map(|(g, u)| [g, u].concat()).collect(),
        ))
    }

    /// `kv_b_proj` of a layer: every head's key part (transposed) and value part, by rank.
    fn key_value(&self, src: &str, dst: &str, heads: usize) -> Result<[PreparedShardedEntry; 2]> {
        let c = &self.cfg.hy4;
        let (nope, value, latent) = (c.qk_nope_head_dim, c.v_head_dim, c.kv_lora_rank);
        let key = format!("{src}.kv_b_proj.weight");
        let (bytes, shape) = self.fp16(&key)?;
        if shape != [heads * (nope + value), latent] || !heads.is_multiple_of(self.tp) {
            bail!("'{key}' has shape {shape:?} for {heads} heads");
        }
        let local = heads / self.tp;
        let row = latent * 2;
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        for r in 0..self.tp {
            let mut k = vec![0u8; local * latent * nope * 2];
            let mut v = Vec::with_capacity(local * value * row);
            for h in 0..local {
                let head = &bytes[(r * local + h) * (nope + value) * row..][..(nope + value) * row];
                for (d, line) in head[..nope * row].chunks_exact(row).enumerate() {
                    for (l, x) in line.chunks_exact(2).enumerate() {
                        k[((h * latent + l) * nope + d) * 2..][..2].copy_from_slice(x);
                    }
                }
                v.extend_from_slice(&head[nope * row..]);
            }
            keys.push(k);
            values.push(v);
        }
        Ok([
            sharded(
                format!("{dst}.w_uk.weight"),
                vec![local, latent, nope],
                keys,
            ),
            sharded(
                format!("{dst}.w_uv.weight"),
                vec![local, value, latent],
                values,
            ),
        ])
    }

    /// The mixing weights of a block in the shape that the kernels read, the rows it lacks as zeros.
    fn mix(&self, src: [String; 3], dst: &str) -> Result<Vec<PreparedRepEntry>> {
        let [weight, base, scale] = src;
        let (mut w, shape) = self.fp16(&weight)?;
        let [rows, cols] = shape[..] else {
            bail!("'{weight}' has shape {shape:?}")
        };
        w.resize(MIX_ROWS * cols * 2, 0);
        let (mut b, mut s) = (self.fp32(&base)?, self.fp32(&scale)?);
        if b.len() != rows || rows > 8 || s.len() * 4 != rows {
            bail!("'{base}' and '{scale}' do not fit {rows} rows");
        }
        b.resize(MIX_ROWS, 0.0);
        s.resize(3, 0.0);
        Ok(vec![
            rep_fp16(format!("{dst}.weight"), vec![MIX_ROWS, cols], w),
            rep_fp32(format!("{dst}.base"), vec![MIX_ROWS], &b),
            rep_fp32(format!("{dst}.scale"), vec![3], &s),
        ])
    }

    fn replicated(&self, l: usize) -> Result<Vec<PreparedRepEntry>> {
        let (src, dst) = (format!("model.layers.{l}"), format!("layers.{l}"));
        // The projections of a block's input stand one behind the other: read as one matrix, they take one
        // launch in a short pass.
        let same = |n: &str| (format!("self_attn.{n}"), format!("self_attn.{n}"));
        let index = |from: &str, to: &str| {
            (
                format!("self_attn.compressed_indexer.{from}"),
                format!("self_attn.indexer.{to}.weight"),
            )
        };
        let mut names = vec![same("q_a_proj.weight"), same("kv_a_proj_with_mqa.weight")];
        if self.cfg.hy4.is_sparse(l) {
            names.extend([
                index("token_key_projection.weight", "key"),
                index("head_weight_projection.weight", "head_weights"),
                index("token_key_norm.weight", "key_norm"),
                index("key_value_projection.weight", "pool_value"),
                index("key_gate_projection.weight", "pool_gate"),
                index("intra_group_ape", "pool_bias"),
                index("key_norm.weight", "pool_norm"),
                index("query_projection.weight", "query"),
            ]);
        }
        names.extend([
            same("q_a_layernorm.weight"),
            same("kv_a_layernorm.weight"),
            same("post_proj_norm.weight"),
        ]);
        for norm in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            names.push((norm.into(), norm.into()));
        }
        if l < self.cfg.hy4.dense_layers {
            names.push((
                "mlp.post_fc2_norm.weight".into(),
                "mlp.out_norm.weight".into(),
            ));
        } else {
            for (from, to) in [
                ("combine_output_norm.weight", "out_norm.weight"),
                ("gate.weight", "gate.weight"),
                ("routed_expert_down_proj.weight", "expert_in.weight"),
                ("routed_expert_up_proj.weight", "expert_out.weight"),
            ] {
                names.push((format!("mlp.{from}"), format!("mlp.{to}")));
            }
        }
        let mut out = Vec::new();
        for (from, to) in names {
            let entry =
                prepare_rep_fp16_entry(self.store, &format!("{src}.{from}"), format!("{dst}.{to}"));
            out.push(entry?);
        }
        if l >= self.cfg.hy4.dense_layers {
            out.push(prepare_rep_fp32_entry(
                self.store,
                &format!("{src}.mlp.gate.e_score_correction_bias"),
                format!("{dst}.mlp.gate.bias"),
            )?);
        }
        for (from, to) in [("hc_attn_layer", "mix_attn"), ("hc_mlp_layer", "mix_ffn")] {
            let part = |n: &str| format!("{src}.{from}.hc_pre.hc_{n}");
            out.extend(self.mix(
                [part("fn"), part("base"), part("scale")],
                &format!("{dst}.{to}"),
            )?);
        }
        if self.cfg.hy4.ngram.layers.contains(&l) {
            out.extend(self.ngram(&format!("{src}.engram_layer"), &format!("{dst}.ngram"))?);
        }
        Ok(out)
    }

    /// What an n-gram layer holds beside its table.
    fn ngram(&self, src: &str, dst: &str) -> Result<Vec<PreparedRepEntry>> {
        let (n, streams) = (&self.cfg.hy4.ngram, self.cfg.hy4.streams);
        let hidden = self.cfg.hidden_size;
        let mut weights = Vec::new();
        let (mut bias, mut gate, mut offsets) = (Vec::new(), Vec::new(), Vec::new());
        for s in 0..streams {
            weights.extend(self.fp16(&format!("{src}.key_projs.{s}.weight"))?.0);
            bias.extend(self.fp32(&format!("{src}.key_projs.{s}.bias"))?);
            let query = self.fp32(&format!("{src}.norm_query.{s}.weight"))?;
            let key = self.fp32(&format!("{src}.norm_key.{s}.weight"))?;
            gate.extend(query.iter().zip(&key).map(|(q, k)| q * k));
            offsets.extend(self.fp32(&format!("{src}.unified_per_hc_scales.{s}"))?);
        }
        weights.extend(self.fp16(&format!("{src}.value_proj.weight"))?.0);
        bias.extend(self.fp32(&format!("{src}.value_proj.bias"))?);
        let mut heads = Vec::new();
        for h in 0..n.heads() {
            heads.extend(self.fp32(&format!("{src}.lookup_per_head_norms.{h}.weight"))?);
        }
        let value = self.fp32(&format!("{src}.unified_pre_gamma"))?;
        let kv = [(streams + 1) * hidden, n.heads() * n.row_dim];
        if weights.len() != kv[0] * kv[1] * 2
            || value.len() != hidden
            || gate.len() != streams * hidden
        {
            bail!("'{src}' does not have the sizes of the config");
        }
        Ok(vec![
            rep_fp16(format!("{dst}.kv.weight"), kv.to_vec(), weights),
            rep_fp32(format!("{dst}.kv.bias"), vec![streams + 1, hidden], &bias),
            rep_fp32(format!("{dst}.gate"), vec![streams, hidden], &gate),
            rep_fp32(format!("{dst}.offsets"), vec![streams, hidden], &offsets),
            rep_fp32(format!("{dst}.value"), vec![hidden], &value),
            rep_fp32(format!("{dst}.heads"), vec![n.heads(), n.row_dim], &heads),
        ])
    }

    /// The parts of a layer's attention that belong to heads.
    fn heads(&self, a: &str, b: &str, heads: usize) -> Result<Vec<PreparedShardedEntry>> {
        let mut out = vec![
            self.by_rows(
                &format!("{a}.q_b_proj.weight"),
                format!("{b}.q_b_proj.weight"),
            )?,
            self.by_rows(
                &format!("{a}.linear_gate.weight"),
                format!("{b}.out_gate.weight"),
            )?,
            self.by_cols(&format!("{a}.o_proj.weight"), format!("{b}.o_proj.weight"))?,
        ];
        out.extend(self.key_value(a, b, heads)?);
        let sink = self.fp32(&format!("{a}.learnable_sink_param"))?;
        if sink.len() != heads {
            bail!(
                "'{a}.learnable_sink_param' has {} values for {heads} heads",
                sink.len()
            );
        }
        out.push(PreparedShardedEntry {
            name: format!("{b}.sink"),
            dtype: "fp32",
            layout: "row_major",
            shape: vec![(heads / self.tp) as i64],
            per_rank: sink.chunks(heads / self.tp).map(f32_bytes).collect(),
        });
        Ok(out)
    }

    fn mlp(&self, from: &str, to: &str) -> Result<[PreparedShardedEntry; 2]> {
        Ok([
            self.gate_up(from, format!("{to}.gate_up_proj.weight"))?,
            self.by_cols(
                &format!("{from}.down_proj.weight"),
                format!("{to}.down_proj.weight"),
            )?,
        ])
    }

    fn sharded(&self, l: usize) -> Result<Vec<PreparedShardedEntry>> {
        let (src, dst) = (format!("model.layers.{l}"), format!("layers.{l}"));
        let (a, b) = (format!("{src}.self_attn"), format!("{dst}.self_attn"));
        let mut out = self.heads(&a, &b, self.cfg.hy4.heads(l))?;
        let (from, to) = if l < self.cfg.hy4.dense_layers {
            (format!("{src}.mlp"), format!("{dst}.mlp"))
        } else {
            (
                format!("{src}.mlp.shared_experts"),
                format!("{dst}.mlp.shared"),
            )
        };
        out.extend(self.mlp(&from, &to)?);
        Ok(out)
    }

    /// The drafter (`dfly_layers`): what every rank holds of it.
    fn draft_replicated(&self, layers: usize) -> Result<Vec<PreparedRepEntry>> {
        let src = "model.dfly_layers";
        let mut names = Vec::new();
        for l in 0..layers {
            for n in [
                "self_attn.q_a_proj.weight",
                "self_attn.kv_a_proj_with_mqa.weight",
                "self_attn.q_a_layernorm.weight",
                "self_attn.kv_a_layernorm.weight",
                "self_attn.post_proj_norm.weight",
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
            ] {
                names.push((format!("{l}.{n}"), format!("layers.{l}.{n}")));
            }
        }
        for (from, to) in [
            ("mtp_fusion.enorm.weight", "fuse.token_norm.weight"),
            ("mtp_fusion.hnorm.weight", "fuse.hidden_norm.weight"),
            ("mtp_fusion.eh_proj.weight", "fuse.proj.weight"),
            (
                "logit_correction.embed_norm.weight",
                "correct.token_norm.weight",
            ),
            (
                "logit_correction.hidden_norm.weight",
                "correct.hidden_norm.weight",
            ),
            ("logit_correction.down_proj.weight", "correct.down.weight"),
            ("final_norm.weight", "norm.weight"),
        ] {
            names.push((from.to_string(), to.to_string()));
        }
        let mut out = names
            .into_iter()
            .map(|(from, to)| {
                prepare_rep_fp16_entry(self.store, &format!("{src}.{from}"), format!("draft.{to}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let head = format!("{src}.confidence_head.proj");
        let (weight, shape) = self.fp16(&format!("{head}.weight"))?;
        out.push(rep_fp16(
            "draft.sure.weight".into(),
            vec![shape.iter().product()],
            weight,
        ));
        let bias = self.fp32(&format!("{head}.bias"))?;
        out.push(rep_fp32("draft.sure.bias".into(), vec![1], &bias));
        // The gates of the three positions that the target's hidden state goes into.
        let mut gates = Vec::new();
        for gate in ["gate", "gate1", "gate2"] {
            gates.extend(self.fp32(&format!("{src}.mtp_fusion.{gate}"))?);
        }
        let scale = self.fp32(&format!("{src}.logit_correction.slot_scale"))?;
        out.push(rep_fp32(
            "draft.fuse.gates".into(),
            vec![3, gates.len() / 3],
            &gates,
        ));
        out.push(rep_fp32(
            "draft.correct.scale".into(),
            vec![scale.len()],
            &scale,
        ));
        Ok(out)
    }

    fn draft_sharded(&self, layers: usize) -> Result<Vec<PreparedShardedEntry>> {
        let src = "model.dfly_layers";
        let mut out = Vec::new();
        let correct = |n: &str| format!("{src}.logit_correction.{n}.weight");
        out.push(self.by_rows(&correct("out_proj"), "draft.correct.out.weight".into())?);
        // The correction reads a position's hidden state beside the token picked before it. The first is
        // known for all positions at once, so each side has a matrix of its own: the gate's rows, then
        // those of what it gates.
        let gate = self.by_rows(&correct("gate_proj"), String::new())?;
        let up = self.by_rows(&correct("up_proj"), String::new())?;
        let (rows, width) = (gate.shape[0] as usize, gate.shape[1] as usize / 2);
        for (side, name) in ["hidden", "token"].into_iter().enumerate() {
            let half = |whole: &[u8]| -> Vec<u8> {
                let row = whole.chunks_exact(4 * width);
                row.flat_map(|r| &r[side * 2 * width..][..2 * width])
                    .copied()
                    .collect()
            };
            let both = gate.per_rank.iter().zip(&up.per_rank);
            out.push(sharded(
                format!("draft.correct.{name}.weight"),
                vec![2 * rows, width],
                both.map(|(g, u)| [half(g), half(u)].concat()).collect(),
            ));
        }
        for l in 0..layers {
            let (from, to) = (format!("{src}.{l}"), format!("draft.layers.{l}"));
            let (a, b) = (format!("{from}.self_attn"), format!("{to}.self_attn"));
            out.extend(self.heads(&a, &b, self.cfg.hy4.sparse_heads)?);
            out.extend(self.mlp(&format!("{from}.mlp"), &format!("{to}.mlp"))?);
        }
        Ok(out)
    }

    /// Layers of the drafter in the checkpoint.
    fn draft_layers(&self) -> usize {
        (0..)
            .take_while(|l| {
                let key = format!("model.dfly_layers.{l}.input_layernorm.weight");
                self.store.has(&key)
            })
            .count()
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn dims(shape: Vec<usize>) -> Vec<i64> {
    shape.into_iter().map(|d| d as i64).collect()
}

fn sharded(name: String, shape: Vec<usize>, per_rank: Vec<Vec<u8>>) -> PreparedShardedEntry {
    PreparedShardedEntry {
        name,
        dtype: "fp16",
        layout: "row_major",
        shape: dims(shape),
        per_rank,
    }
}

fn rep_fp16(name: String, shape: Vec<usize>, bytes: Vec<u8>) -> PreparedRepEntry {
    PreparedRepEntry {
        name,
        bytes,
        dtype: "fp16",
        layout: "row_major",
        shape: dims(shape),
    }
}

fn rep_fp32(name: String, shape: Vec<usize>, v: &[f32]) -> PreparedRepEntry {
    PreparedRepEntry {
        name,
        bytes: f32_bytes(v),
        dtype: "fp32",
        layout: "row_major",
        shape: dims(shape),
    }
}

const DRAFT_HEAD: &str = "draft.head.weight";

/// The large matrices outside of the experts. The router stays as it is: it decides which experts run.
const DENSE: [&str; 15] = [
    ".self_attn.q_a_proj.weight",
    ".self_attn.kv_a_proj_with_mqa.weight",
    ".self_attn.q_b_proj.weight",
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
fn goes_in_int8(bits: u8, name: &str, shape: &[i64]) -> bool {
    let fits = matches!(shape, [rows, cols] if rows % 32 == 0 && cols % 128 == 0);
    bits == 8 && fits && DENSE.iter().any(|end| name.ends_with(end))
}

/// Codes and scales in place of a matrix in FP16.
fn in_int8(e: PreparedShardedEntry) -> Result<[ShardedTensor; 2]> {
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
fn emit_replicated(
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
fn emit_sharded(
    writers: &mut [StreamingOnecwWriter],
    entries: Vec<PreparedShardedEntry>,
    bits: u8,
) -> Result<()> {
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

/// Writes `ngram.json`: for every layer with a table where its rows start and what it hashes with, and
/// the token map. The tables are the checkpoint's own files; a checkpoint folder without them names
/// another file with the same rows in `ngram_table.json` (`{"path": ..., "offset": ...}`, the layers'
/// rows one behind the other).
fn write_ngram(src: &Source<'_>, seed: i64, model_dir: &Path, out_dir: &Path) -> Result<()> {
    let n = &src.cfg.hy4.ngram;
    if n.layers.is_empty() {
        return Ok(());
    }
    let elsewhere: Option<(PathBuf, u64)> = match fs::read(model_dir.join("ngram_table.json")) {
        Ok(raw) => {
            let v: Value = serde_json::from_slice(&raw)?;
            let path = v["path"].as_str().context("ngram_table.json: no path")?;
            Some((
                path.into(),
                v["offset"]
                    .as_u64()
                    .context("ngram_table.json: no offset")?,
            ))
        }
        Err(_) => None,
    };
    let mut before = 0u64;
    let mut layers = Vec::new();
    for (i, &l) in n.layers.iter().enumerate() {
        let rows: i64 = n.buckets.get(i).map_or(0, |b| b.iter().sum());
        let key = format!("model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight");
        let (path, offset) = match (&elsewhere, src.store.location(&key)) {
            (Some((path, offset)), _) => (path.clone(), offset + before),
            (None, Some(at)) => {
                let meta = src.store.meta(&key).context("no table")?;
                if meta.dtype != RawStDtype::Bf16 || meta.shape != [rows as usize, n.row_dim] {
                    bail!("'{key}' is {:?} {:?}", meta.dtype, meta.shape);
                }
                at
            }
            (None, None) => bail!("no '{key}' in the checkpoint and no ngram_table.json beside it"),
        };
        before += rows as u64 * n.row_dim as u64 * 2;
        let multipliers = hash_multipliers(seed, l)
            .with_context(|| format!("no hash multipliers for engram_seed {seed}, layer {l}"))?;
        layers.push(json!({
            "path": fs::canonicalize(&path).unwrap_or(path),
            "offset": offset,
            "multipliers": multipliers,
        }));
    }
    let key = format!("model.layers.{}.engram_layer.lookup_table", n.layers[0]);
    let meta = src
        .store
        .meta(&key)
        .with_context(|| format!("missing '{key}'"))?;
    if meta.dtype != RawStDtype::I32 {
        bail!("'{key}' is {:?}", meta.dtype);
    }
    fs::write(
        out_dir.join("ngram_tokens.i32"),
        src.store.read_tensor(&key)?,
    )?;
    fs::write(
        out_dir.join("ngram.json"),
        serde_json::to_string_pretty(&json!({ "layers": layers }))?,
    )?;
    Ok(())
}

pub fn pack_hy4(model_dir: &Path, out_dir: &Path, opts: &Hy4PackOptions) -> Result<PackSummary> {
    let t0 = Instant::now();
    let tp = opts.tp_size.max(1);
    let cfg = ModelConfig::from_model_dir(model_dir)?;
    let root: Value = serde_json::from_str(&fs::read_to_string(model_dir.join("config.json"))?)?;
    let seed = root
        .pointer("/text_config/engram_seed")
        .or_else(|| root.get("engram_seed"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let store = RawSafetensorsStore::open(model_dir)?;
    let src = Source {
        store: &store,
        cfg: &cfg,
        tp,
    };
    fs::create_dir_all(out_dir)?;
    let arch = cfg.architecture.as_str();
    let mut writers = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                0,
                Some(0),
                Some(cfg.num_hidden_layers),
                arch,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let mut whole = vec![prepare_rep_fp16_entry(
        &store,
        "model.norm.weight",
        "norm.weight".into(),
    )?];
    let head = |n: &str| format!("model.hc_head.hc_head_{n}");
    whole.extend(src.mix([head("fn"), head("base"), head("scale")], "mix_head")?);
    for l in 0..=cfg.num_hidden_layers {
        emit_replicated(&mut writers, std::mem::take(&mut whole), opts.dense_bits)?;
        if l < cfg.num_hidden_layers {
            whole = src.replicated(l)?;
        }
    }
    let draft = src.draft_layers();
    if draft > 0 {
        emit_replicated(&mut writers, src.draft_replicated(draft)?, opts.dense_bits)?;
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    let ends = [
        src.by_rows("model.embed_tokens.weight", "embed_tokens.weight".into())?,
        src.by_rows("lm_head.weight", "lm_head.weight".into())?,
    ];
    write_sharded_entries_parallel(&mut writers, &ends, false)?;
    if draft > 0 {
        // The drafter's words come from a copy in fewer bits: the check that follows reads the whole ones.
        let [_, mut head] = ends;
        head.name = DRAFT_HEAD.into();
        if goes_in_int8(opts.dense_bits, &head.name, &head.shape) {
            emit_sharded(&mut writers, vec![head], opts.dense_bits)?;
        }
    }
    for l in 0..cfg.num_hidden_layers {
        emit_sharded(&mut writers, src.sharded(l)?, opts.dense_bits)?;
        if l >= cfg.hy4.dense_layers {
            let experts = prepare_moe_or_dense_mlp(
                &store,
                &format!("model.layers.{l}.mlp"),
                &format!("layers.{l}.mlp"),
                cfg.num_experts,
                cfg.hy4.expert_dim,
                cfg.moe_intermediate_size,
                tp,
                packer_threads(),
            )?;
            write_ranks_parallel(&mut writers, |r, w| {
                write_moe_payload_for_rank(w, &experts, r)
            })?;
        }
        info!(
            layer = l,
            elapsed_s = t0.elapsed().as_secs(),
            "packed layer"
        );
    }
    if draft > 0 {
        emit_sharded(&mut writers, src.draft_sharded(draft)?, opts.dense_bits)?;
    }
    write_ngram(&src, seed, model_dir, out_dir)?;

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    copy_support_files_with_compat(model_dir, out_dir)?;
    fs::write(
        out_dir.join("pack_meta.json"),
        serde_json::to_string_pretty(&json!({
            "family": cfg.family.as_str(), "tp_size": tp, "pp_size": 1, "pp_stage": 0,
        }))?,
    )?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch.to_string(),
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes: stats.iter().map(|s| s.data_bytes).sum(),
        arena_bytes: stats.first().map_or(0, |s| s.arena_bytes),
        replicated_bytes: stats.first().map_or(0, |s| s.replicated_bytes),
        elapsed_s: t0.elapsed().as_secs_f64(),
        has_mtp: false,
        has_dflash2: false,
    })
}

#[cfg(test)]
#[path = "pack_hy4_tests.rs"]
mod tests;
