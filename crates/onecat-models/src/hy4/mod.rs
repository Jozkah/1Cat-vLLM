// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Hy4.1-flash (`HYV4FlashForCausalLM`): 42 layers whose blocks read a mix of four streams and add their
//! output to each. Twelve layers search the whole context with an index that has one key for four
//! tokens; thirty see the last 512. Attention is multi-head latent, with a learned sink and a gate on
//! its output. 512 experts work in half the width. Four layers look up rows for the token's n-grams in a
//! table that stays in host memory.

mod alone;
mod attention;
mod dense;
mod draft;
mod ffn;
mod index;
mod init;
mod ngram;
mod pictures;
mod runner;
mod short;
mod sure;
mod turns;
mod weights;
mod window;
mod windows;

use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr};
use onecat_plan::{AccelerationProfile, Hy4Config};
use onecat_weights::WeightArena;

use crate::blocks::{StepDeviceStaging, UnifiedLmHead, VocabParallelEmbed};

use alone::Alone;
use draft::Drafter;
use ngram::NgramHost;
use pictures::Pictures;
use turns::Turns;
use weights::{Layer, Mix};
use windows::Windows;

/// Numbers of the latent and of the rope part of a cached row, and of a query head's two parts.
const LATENT: i32 = 512;
const ROPE: i32 = 64;
const ROW: i32 = LATENT + ROPE;
const NOPE: i32 = 192;
const VALUE: i32 = 256;
/// Tokens that a query of a sparse layer reads, and pools that a rank proposes for them.
const TOPK: i32 = 2048;
const POOLS: i32 = 512;
/// Rows that the ranks exchange, search with and look up at a time.
const EXCHANGE_ROWS: usize = 512;
const SEARCH_ROWS: usize = 256;
const NGRAM_ROWS: usize = 512;
/// Rows of the mixing weights that the kernels read for every block.
const MIX_ROWS: usize = 24;

/// Sizes that do not change after the start.
struct Shape {
    tp: usize,
    dcp: usize,
    dcp_rank: usize,
    hidden: i32,
    q_rank: i32,
    streams: usize,
    eps: f32,
    block: i32,
    max_position: i32,
    experts: i32,
    active_experts: i32,
    shared_inner: i32,
    dense_inner: i32,
    kv_blocks: usize,
    dummy_block: i32,
    phys_dummy_block: i32,
    score_stride: usize,
    max_owned_blocks: usize,
    max_context: i32,
    /// Tokens of the longest pass.
    step_rows: usize,
}

/// A layer's caches. The index's part is there in the sparse layers only.
struct Cache {
    latent: DeviceBuffer,
    scales: DeviceBuffer,
    rope: DeviceBuffer,
    index: Option<IndexCache>,
}

struct IndexCache {
    tokens: DeviceBuffer,
    pools: DeviceBuffer,
    scales: DeviceBuffer,
}

struct Scratch {
    streams: DeviceBuffer,
    normed: DeviceBuffer,
    out: DeviceBuffer,
    pre: DeviceBuffer,
    /// The weights of a block's output, and room for those of the next one's.
    post: [DeviceBuffer; 2],
    comb: DeviceBuffer,
    identity: DeviceBuffer,
    mixes: DeviceBuffer,
    q_latent: DeviceBuffer,
    /// Queries of all heads, then the values that attention brings back, by head.
    heads: DeviceBuffer,
    queries: DeviceBuffer,
    kv: DeviceBuffer,
    gate: DeviceBuffer,
    latents: DeviceBuffer,
    gathered: DeviceBuffer,
    partial: DeviceBuffer,
    received: DeviceBuffer,
    index_key: DeviceBuffer,
    index_query: DeviceBuffer,
    index_weights: DeviceBuffer,
    index_weights_f32: DeviceBuffer,
    scores: DeviceBuffer,
    owned: DeviceBuffer,
    owned_counts: DeviceBuffer,
    last_visible: DeviceBuffer,
    pairs: DeviceBuffer,
    all_pairs: DeviceBuffer,
    found: DeviceBuffer,
    recent: DeviceBuffer,
    expert_in: DeviceBuffer,
    expert_out: DeviceBuffer,
    route_ids: DeviceBuffer,
    route_weights: DeviceBuffer,
    route_logits: DeviceBuffer,
    gate_up: DeviceBuffer,
    inner: DeviceBuffer,
    ngram_rows: DeviceBuffer,
    ngram_kv: DeviceBuffer,
    work: DeviceBuffer,
}

pub struct Hy4Rank {
    _arena: WeightArena,
    cfg: Hy4Config,
    accel: AccelerationProfile,
    shape: Shape,
    embed: VocabParallelEmbed,
    lm_head: UnifiedLmHead,
    layers: Vec<Layer>,
    head_mix: Mix,
    final_norm: DevicePtr,
    sparse_rope: DeviceBuffer,
    window_rope: DeviceBuffer,
    caches: Vec<Cache>,
    step_io: StepDeviceStaging,
    windows: Windows,
    alone: Alone,
    turns: Turns,
    pictures: Option<Pictures>,
    ngram: Option<NgramHost>,
    draft: Option<Drafter>,
    /// The drafter's slots by the rows of the last pass, if that was a plain step.
    left_states: Vec<i32>,
    s: Scratch,
}

fn at(buf: &DeviceBuffer, bytes: usize) -> DevicePtr {
    DevicePtr::from_buf_offset(buf, bytes)
}

fn at_mut(buf: &DeviceBuffer, bytes: usize) -> DeviceMutPtr {
    DeviceMutPtr::from_buf_offset(buf, bytes)
}
