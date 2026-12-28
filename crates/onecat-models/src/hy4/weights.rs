// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The weights of a rank, as the packer named them.

use anyhow::{Result, bail};
use onecat_ops::DevicePtr;
use onecat_plan::ModelConfig;
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::moe_dispatch::MoeExperts;

use super::dense::Dense;
use super::{MIX_ROWS, NOPE, ROPE, VALUE};

/// How a block mixes the streams into its input and spreads its output over them.
pub(super) struct Mix {
    pub(super) weight: DevicePtr,
    pub(super) base: DevicePtr,
    pub(super) scale: DevicePtr,
}

pub(super) struct Index {
    pub(super) key: LinearWeight,
    pub(super) key_norm: DevicePtr,
    pub(super) pool_value: DevicePtr,
    pub(super) pool_gate: DevicePtr,
    pub(super) pool_bias: DevicePtr,
    pub(super) pool_norm: DevicePtr,
    pub(super) query: LinearWeight,
    pub(super) head_weights: LinearWeight,
}

pub(super) struct Attention {
    pub(super) heads: i32,
    /// Which of the two rotations it has.
    pub(super) sparse: bool,
    pub(super) q_a: LinearWeight,
    pub(super) q_norm: DevicePtr,
    pub(super) q_b: Dense,
    pub(super) kv_a: LinearWeight,
    pub(super) kv_norm: DevicePtr,
    pub(super) w_uk: DevicePtr,
    pub(super) w_uv: DevicePtr,
    pub(super) sink: DevicePtr,
    pub(super) gate: Dense,
    pub(super) out: Dense,
    pub(super) out_norm: DevicePtr,
    /// `None`: the layer sees the last tokens only.
    pub(super) index: Option<Index>,
}

pub(super) struct Mlp {
    pub(super) gate_up: LinearWeight,
    pub(super) down: LinearWeight,
}

pub(super) struct Experts {
    pub(super) router: LinearWeight,
    pub(super) router_bias: DevicePtr,
    pub(super) into: LinearWeight,
    pub(super) out: LinearWeight,
    pub(super) experts: MoeExperts,
}

pub(super) struct Ngram {
    pub(super) kv: LinearWeight,
    pub(super) kv_bias: DevicePtr,
    pub(super) gate: DevicePtr,
    pub(super) offsets: DevicePtr,
    pub(super) value: DevicePtr,
    pub(super) heads: DevicePtr,
}

pub(super) struct Layer {
    pub(super) attn_mix: Mix,
    pub(super) attn_norm: DevicePtr,
    pub(super) attn: Attention,
    pub(super) ffn_mix: Mix,
    pub(super) ffn_norm: DevicePtr,
    /// The dense layer's MLP, or the expert that every token goes to.
    pub(super) mlp: Mlp,
    pub(super) experts: Option<Experts>,
    pub(super) ffn_out_norm: DevicePtr,
    pub(super) ngram: Option<Ngram>,
}

pub(super) fn tensor(arena: &WeightArena, name: &str, shape: &[usize]) -> Result<DevicePtr> {
    let (meta, ptr) = arena.get(name)?;
    if meta.shape.len() != shape.len() || meta.shape.iter().zip(shape).any(|(a, b)| *a != *b as i64)
    {
        bail!("'{name}' has shape {:?}, expected {shape:?}", meta.shape);
    }
    Ok(DevicePtr::from_raw(ptr))
}

pub(super) fn mix(arena: &WeightArena, name: &str, width: usize) -> Result<Mix> {
    Ok(Mix {
        weight: tensor(arena, &format!("{name}.weight"), &[MIX_ROWS, width])?,
        base: tensor(arena, &format!("{name}.base"), &[MIX_ROWS])?,
        scale: tensor(arena, &format!("{name}.scale"), &[3])?,
    })
}

pub(super) fn linear(
    arena: &WeightArena,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<LinearWeight> {
    let w = LinearWeight::resolve(arena, name)?;
    if w.out_features() != rows as i32 {
        bail!(
            "'{name}' has {} outputs, expected {rows} (from {cols})",
            w.out_features()
        );
    }
    Ok(w)
}

fn index(arena: &WeightArena, name: &str, cfg: &ModelConfig) -> Result<Index> {
    let (c, dim) = (&cfg.hy4, cfg.hy4.index_head_dim);
    let part = |n: &str, shape: &[usize]| tensor(arena, &format!("{name}.{n}.weight"), shape);
    Ok(Index {
        key: linear(arena, &format!("{name}.key"), dim, cfg.hidden_size)?,
        key_norm: part("key_norm", &[dim])?,
        pool_value: part("pool_value", &[dim, dim])?,
        pool_gate: part("pool_gate", &[dim, dim])?,
        pool_bias: part("pool_bias", &[c.index_pool, dim])?,
        pool_norm: part("pool_norm", &[dim])?,
        query: linear(
            arena,
            &format!("{name}.query"),
            c.index_heads * dim,
            c.q_lora_rank,
        )?,
        head_weights: linear(
            arena,
            &format!("{name}.head_weights"),
            c.index_heads,
            cfg.hidden_size,
        )?,
    })
}

/// The attention of layer `name` with `heads` heads on this rank. `picks`: the index, if it has one.
pub(super) fn attention(
    arena: &WeightArena,
    name: &str,
    cfg: &ModelConfig,
    (heads, sparse): (usize, bool),
    picks: Option<Index>,
) -> Result<Attention> {
    let (c, hidden, a) = (&cfg.hy4, cfg.hidden_size, format!("{name}.self_attn"));
    let (nope, value) = (NOPE as usize, VALUE as usize);
    let (latent, row, per_head) = (c.kv_lora_rank, c.kv_row(), nope + ROPE as usize);
    let part = |n: &str, rows: usize, cols: usize| linear(arena, &format!("{a}.{n}"), rows, cols);
    let dense = |n: &str, rows, cols| Dense::resolve(arena, &format!("{a}.{n}"), rows, cols);
    let of = |n: &str, shape: &[usize]| tensor(arena, &format!("{a}.{n}"), shape);
    Ok(Attention {
        heads: heads as i32,
        sparse,
        q_a: part("q_a_proj", c.q_lora_rank, hidden)?,
        q_norm: of("q_a_layernorm.weight", &[c.q_lora_rank])?,
        q_b: dense("q_b_proj", heads * per_head, c.q_lora_rank)?,
        kv_a: part("kv_a_proj_with_mqa", row, hidden)?,
        kv_norm: of("kv_a_layernorm.weight", &[latent])?,
        w_uk: of("w_uk.weight", &[heads, latent, nope])?,
        w_uv: of("w_uv.weight", &[heads, value, latent])?,
        sink: of("sink", &[heads])?,
        gate: dense("out_gate", heads * value, hidden)?,
        out: dense("o_proj", hidden, heads * value)?,
        out_norm: of("post_proj_norm.weight", &[hidden])?,
        index: picks,
    })
}

pub(super) fn mlp(arena: &WeightArena, name: &str, hidden: usize, inner: usize) -> Result<Mlp> {
    Ok(Mlp {
        gate_up: linear(arena, &format!("{name}.gate_up_proj"), 2 * inner, hidden)?,
        down: linear(arena, &format!("{name}.down_proj"), hidden, inner)?,
    })
}

pub(super) fn layers(arena: &WeightArena, cfg: &ModelConfig, tp: usize) -> Result<Vec<Layer>> {
    let (c, hidden) = (&cfg.hy4, cfg.hidden_size);
    (0..cfg.num_hidden_layers)
        .map(|l| {
            let p = format!("layers.{l}");
            let picks = if c.is_sparse(l) {
                Some(index(arena, &format!("{p}.self_attn.indexer"), cfg)?)
            } else {
                None
            };
            let attn = attention(arena, &p, cfg, (c.heads(l) / tp, c.is_sparse(l)), picks)?;
            let m = format!("{p}.mlp");
            let dense = l < c.dense_layers;
            let (at, inner) = if dense {
                (m.clone(), cfg.intermediate_size / tp)
            } else {
                (format!("{m}.shared"), cfg.moe_intermediate_size / tp)
            };
            let experts = if dense {
                None
            } else {
                Some(Experts {
                    router: linear(arena, &format!("{m}.gate"), cfg.num_experts, hidden)?,
                    router_bias: tensor(arena, &format!("{m}.gate.bias"), &[cfg.num_experts])?,
                    into: linear(arena, &format!("{m}.expert_in"), c.expert_dim, hidden)?,
                    out: linear(arena, &format!("{m}.expert_out"), hidden, c.expert_dim)?,
                    experts: MoeExperts::resolve(arena, &format!("{m}.experts"))?,
                })
            };
            let n = format!("{p}.ngram");
            let (s, h, d) = (c.streams, c.ngram.heads(), c.ngram.row_dim);
            let ngram = if c.ngram.layers.contains(&l) {
                Some(Ngram {
                    kv: linear(arena, &format!("{n}.kv"), (s + 1) * hidden, h * d)?,
                    kv_bias: tensor(arena, &format!("{n}.kv.bias"), &[s + 1, hidden])?,
                    gate: tensor(arena, &format!("{n}.gate"), &[s, hidden])?,
                    offsets: tensor(arena, &format!("{n}.offsets"), &[s, hidden])?,
                    value: tensor(arena, &format!("{n}.value"), &[hidden])?,
                    heads: tensor(arena, &format!("{n}.heads"), &[h, d])?,
                })
            } else {
                None
            };
            Ok(Layer {
                attn_mix: mix(arena, &format!("{p}.mix_attn"), s * hidden)?,
                attn_norm: tensor(arena, &format!("{p}.input_layernorm.weight"), &[hidden])?,
                attn,
                ffn_mix: mix(arena, &format!("{p}.mix_ffn"), s * hidden)?,
                ffn_norm: tensor(
                    arena,
                    &format!("{p}.post_attention_layernorm.weight"),
                    &[hidden],
                )?,
                mlp: mlp(arena, &at, hidden, inner)?,
                experts,
                ffn_out_norm: tensor(arena, &format!("{m}.out_norm.weight"), &[hidden])?,
                ngram,
            })
        })
        .collect()
}
