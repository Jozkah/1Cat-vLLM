// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Binds the weights, allocates what a pass works in, and gives the rest of the memory to the caches.

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, OnecatStream, Session};
use onecat_plan::{ModelConfig, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::{
    DEFAULT_DEFERRED_RUNTIME_BYTES, LmHeadConfig, LmHeadWeight, PostKvDeferredReserve,
    StepDeviceStaging, StepStagingConfig, UnifiedLmHead, VocabParallelEmbed,
    default_graph_headroom_bytes, query_live_kv_budget,
};

use super::alone::Alone;
use super::draft::{Drafter, MOST_SEQS, state_places};
use super::ngram::NgramHost;
use super::pictures::Pictures;
use super::turns::Turns;
use super::weights;
use super::windows::{WindowSizes, Windows};
use super::{
    Cache, EXCHANGE_ROWS, Hy4Rank, IndexCache, LATENT, NGRAM_ROWS, NOPE, POOLS, ROPE, ROW,
    SEARCH_ROWS, Scratch, Shape, TOPK, VALUE,
};

const WORK_BYTES: usize = 192 << 20;

impl Hy4Rank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let stream = sess.compute_stream();
        let cfg = model.hy4.clone();
        let (tp, dcp) = (plan.tp_size.max(1), plan.dcp_size.max(1));
        let hidden = model.hidden_size;
        if tp != 4 || dcp != 4 || plan.pp_size > 1 {
            bail!("Hy4.1-flash runs on four GPUs of one server (tensor and context parallel)");
        }
        if cfg.kv_lora_rank != LATENT as usize
            || cfg.qk_rope_head_dim != ROPE as usize
            || cfg.qk_nope_head_dim != NOPE as usize
            || cfg.v_head_dim != VALUE as usize
            || cfg.index_topk != TOPK as usize
            || cfg.index_pool * POOLS as usize != TOPK as usize
            || cfg.streams != 4
        {
            bail!("a config with other sizes than Hy4.1-flash's");
        }
        let max_batch = plan.graph_buckets.iter().copied().max().unwrap_or(1);
        let max_batch = max_batch.max(plan.max_concurrency).max(1);
        let tokens = plan.prefill_chunk.max(max_batch).max(256);
        let block = plan.block_size.max(16);
        let max_position = plan.max_context.max(4096);

        let steps = plan.mtp_steps;
        let of_round = if steps > 0 {
            max_batch.min(MOST_SEQS) * (steps + 1)
        } else {
            0
        };

        let mut embed = VocabParallelEmbed::resolve_from_arena(
            &arena,
            "embed_tokens.weight",
            model.vocab_size as i32,
            hidden as i32,
            rank,
            tp,
        )?;
        embed.alloc_scratch(sess, tokens, stream)?;
        let rows = max_batch.max(of_round);
        let lm_head = lm_head(sess, &arena, model, plan, rank, rows, stream)?;
        let mut layers = weights::layers(&arena, model, tp)?;
        let experts = || layers.iter().filter_map(|l| l.experts.as_ref());
        let bytes = experts().map(|e| e.experts.arrange_bytes()).max();
        if let Some(bytes) = bytes.filter(|&b| b > 0) {
            let work = sess.alloc_buffer(bytes)?;
            for e in layers.iter_mut().filter_map(|l| l.experts.as_mut()) {
                e.experts.arrange(&work, stream)?;
            }
            ops_mem::stream_sync(stream)?;
        }
        let head_mix = weights::mix(&arena, "mix_head", cfg.streams * hidden)?;
        let final_norm = weights::tensor(&arena, "norm.weight", &[hidden])?;

        let rope = |theta: f64| -> Result<_> {
            let rows = max_position + Turns::behind(tokens);
            let cache = sess.alloc_zeroed(rows * ROPE as usize * 4, stream)?;
            let to = DeviceMutPtr::from_buf(&cache);
            ops_attn::rope_init_fp64_cache(to, max_position as i32, ROPE, theta, 1.0, stream)?;
            Ok(cache)
        };
        let (sparse_rope, window_rope) = (rope(cfg.sparse_theta)?, rope(cfg.window_theta)?);

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens: tokens,
                max_batch,
                max_pad_tokens: max_batch.max(of_round),
                max_blocks_per_seq_cap: plan.max_context.div_ceil(block).max(64),
                dummy_kv_block: 0,
                dummy_state_slot: 0,
                has_slot_mapping: true,
                has_state_slots: false,
                has_token_to_seq: true,
                has_mrope_positions: false,
            },
            stream,
        )?;

        // A sequence's blocks go round the ranks, but not always evenly.
        let score_stride = (plan.max_context / dcp + 4096).min(plan.max_context);
        let score_stride = (score_stride / cfg.index_pool).next_multiple_of(64);
        let max_owned_blocks = (score_stride * cfg.index_pool).div_ceil(block);
        let mut shape = Shape {
            tp,
            dcp,
            dcp_rank: plan.dcp_rank(rank),
            hidden: hidden as i32,
            q_rank: cfg.q_lora_rank as i32,
            streams: cfg.streams,
            eps: model.rms_norm_eps,
            block: block as i32,
            max_position: max_position as i32,
            experts: model.num_experts as i32,
            active_experts: model.num_experts_per_tok as i32,
            shared_inner: (model.moe_intermediate_size / tp) as i32,
            dense_inner: (model.intermediate_size / tp) as i32,
            kv_blocks: 0,
            dummy_block: 0,
            phys_dummy_block: 0,
            score_stride,
            max_owned_blocks,
            max_context: plan.max_context as i32,
            step_rows: tokens,
        };
        let s = scratch(sess, model, &shape, tokens, max_batch, stream)?;
        let room = [s.streams.len(), s.queries.len()];
        let pictures = Pictures::load(sess, arena.pack_dir(), (rank, tp), room, stream)?;
        let draft = Drafter::open(sess, &arena, model, (tp, steps, max_batch), stream)?;
        ops_mem::stream_sync(stream)?;

        // The blocks of the layers with a window have to be the same on every rank, so they go by the plan.
        let snapshots = plan.prefix_state.l1_gpu_slots;
        let sizes = WindowSizes {
            window: cfg.window,
            block,
            blocks: cfg.window_blocks((block, dcp), (max_batch, tokens, snapshots)),
            running: state_places(max_batch, draft.as_ref().map(|d| (d.seqs, d.steps))),
            snapshots,
            requests: max_batch,
            stride: plan.max_context.div_ceil(block).max(64),
            step_rows: tokens,
        };
        let windows = Windows::new(sess, &sizes, (dcp, shape.dcp_rank), stream)?;
        let alone = Alone::new(sess, tokens, cfg.window)?;
        // The caches of the others get what is left.
        let of_block = block * cfg.token_bytes();
        let host_tables = if cfg.ngram.layers.is_empty() {
            0
        } else {
            cfg.ngram.layers.len() * tokens * cfg.ngram.heads() * cfg.ngram.row_dim * 2 + tokens * 4
        };
        let live = query_live_kv_budget(
            sess,
            plan,
            PostKvDeferredReserve {
                vision_workspace_bytes: 0,
                graph_headroom_bytes: default_graph_headroom_bytes(plan.enable_cudagraph, steps),
                prefill_lane_bytes: 0,
                deferred_runtime_bytes: DEFAULT_DEFERRED_RUNTIME_BYTES,
                post_kv_fixed_bytes: 2 * of_block
                    + host_tables
                    + cfg.window_bytes(sizes.blocks, (block, dcp)),
            },
            plan.vram.kv_cache_bytes as usize,
        );
        let kv_blocks = live.avail_bytes / of_block.div_ceil(dcp) / dcp * dcp;
        if kv_blocks < 64 {
            bail!(
                "rank {rank}: {} MB are left for the caches, too few for 64 blocks",
                live.avail_bytes >> 20
            );
        }
        let phys = (kv_blocks + 1).div_ceil(dcp) + 1;
        shape.kv_blocks = kv_blocks;
        shape.dummy_block = kv_blocks as i32;
        shape.phys_dummy_block = phys as i32 - 1;
        let caches = (0..layers.len())
            .map(|l| {
                let rows = if cfg.is_sparse(l) {
                    phys * block
                } else {
                    windows.phys_blocks() * block
                };
                Ok(Cache {
                    latent: sess.alloc_zeroed(rows * LATENT as usize, stream)?,
                    scales: sess.alloc_zeroed(rows * LATENT as usize / 64 * 4, stream)?,
                    rope: sess.alloc_zeroed(rows * ROPE as usize * 2, stream)?,
                    index: if cfg.is_sparse(l) {
                        let pools = rows / cfg.index_pool;
                        Some(IndexCache {
                            tokens: sess.alloc_zeroed(rows * cfg.index_head_dim * 2, stream)?,
                            pools: sess.alloc_zeroed(pools * cfg.index_head_dim, stream)?,
                            scales: sess.alloc_zeroed(pools * 2 * 4, stream)?,
                        })
                    } else {
                        None
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let text = (max_position, tokens);
        let slots = (kv_blocks + 1, block);
        let turns = Turns::new(sess, text, cfg.index_pool, slots, stream)?;
        let ngram = if cfg.ngram.layers.is_empty() {
            None
        } else {
            let slots = (kv_blocks + 1) * block;
            let dir = arena.pack_dir().to_path_buf();
            Some(NgramHost::open(
                sess, &dir, &cfg.ngram, tokens, slots, block,
            )?)
        };
        if rank == 0 {
            info!(
                kv_blocks,
                kv_tokens = kv_blocks * block,
                cache_mb = live.avail_bytes >> 20,
                bytes_per_token = cfg.token_bytes() / dcp,
                step_tokens = tokens,
                drafts = draft.as_ref().map_or(0, |d| d.steps),
                places = plan.max_concurrency,
                window_blocks = sizes.blocks,
                snapshots,
                "initialized Hy4.1-flash"
            );
        }
        Ok(Self {
            _arena: arena,
            cfg,
            accel: plan.accel.clone(),
            shape,
            embed,
            lm_head,
            layers,
            head_mix,
            final_norm,
            sparse_rope,
            window_rope,
            caches,
            step_io,
            windows,
            alone,
            turns,
            pictures,
            ngram,
            draft,
            left_states: Vec::new(),
            s,
        })
    }
}

fn lm_head(
    sess: &Session,
    arena: &WeightArena,
    model: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    rows: usize,
    stream: OnecatStream,
) -> Result<UnifiedLmHead> {
    let weight = LinearWeight::resolve(arena, "lm_head")?;
    let (local, vocab) = (weight.out_features(), model.vocab_size as i32);
    if local * plan.tp_size as i32 != vocab {
        bail!(
            "lm_head has {local} rows on each of {} ranks for {vocab} ids",
            plan.tp_size
        );
    }
    UnifiedLmHead::new(
        sess,
        LmHeadConfig {
            rank,
            tp_size: plan.tp_size,
            vocab_size: vocab,
            hidden_size: model.hidden_size as i32,
            vocab_local: local,
            vocab_offset: rank as i32 * local,
            sharded: true,
            max_logit_rows: rows,
            max_full_logit_rows: rows,
            max_last_hidden_rows: rows,
            alloc_packed_argmax: true,
            alloc_verify_tokens: rows,
            lm_head_policy: plan.accel.lm_head.policy,
            top1_policy: plan.accel.lm_head_top1.policy,
            weight: LmHeadWeight::from_linear(weight),
        },
        stream,
    )
}

fn scratch(
    sess: &Session,
    model: &ModelConfig,
    shape: &Shape,
    tokens: usize,
    max_batch: usize,
    stream: OnecatStream,
) -> Result<Scratch> {
    let c = &model.hy4;
    let (hidden, streams) = (model.hidden_size, c.streams);
    let heads = c.sparse_heads.max(c.window_heads) / shape.tp;
    let half = |rows: usize, width: usize| sess.alloc_buffer(rows * width * 2);
    let word = |rows: usize, width: usize| sess.alloc_buffer(rows * width * 4);
    let exchange = tokens.min(EXCHANGE_ROWS);
    let search = tokens.min(SEARCH_ROWS);
    let part = (exchange * heads * LATENT as usize * 2).next_multiple_of(256)
        + (exchange * heads * 4).next_multiple_of(256);
    let inner = shape.dense_inner.max(shape.shared_inner) as usize;
    let inner = inner.max(c.draft_inner / shape.tp);
    let lookups = tokens.min(NGRAM_ROWS);

    let identity = word(tokens, streams * streams)?;
    let mut one = vec![0f32; tokens * streams * streams];
    for row in one.chunks_exact_mut(streams * streams) {
        row.iter_mut().step_by(streams + 1).for_each(|x| *x = 1.0);
    }
    identity.copy_from_host_slice(&one, stream)?;
    ops_mem::stream_sync(stream)?;

    Ok(Scratch {
        streams: word(tokens, streams * hidden)?,
        normed: half(tokens, hidden)?,
        out: half(tokens, hidden)?,
        pre: word(tokens, streams)?,
        post: [word(tokens, streams)?, word(tokens, streams)?],
        comb: word(tokens, streams * streams)?,
        identity,
        // What the kernels ask for that split a few rows over the whole device.
        mixes: word((tokens * 160).max(tokens + 64 * 80 * 26), 1)?,
        q_latent: half(tokens, c.q_lora_rank)?,
        heads: half(tokens, heads * (NOPE + ROPE).max(VALUE) as usize)?,
        queries: half(tokens, heads * ROW as usize)?,
        kv: half(tokens, ROW as usize)?,
        gate: half(tokens, heads * VALUE as usize)?,
        latents: half(tokens, heads * LATENT as usize)?,
        gathered: half(shape.dcp * exchange, heads * ROW as usize)?,
        partial: sess.alloc_buffer(shape.dcp * part)?,
        received: sess.alloc_buffer(shape.dcp * part)?,
        index_key: half(tokens, c.index_head_dim)?,
        index_query: half(tokens, c.index_heads * c.index_head_dim)?,
        index_weights: half(tokens, c.index_heads)?,
        index_weights_f32: word(search, c.index_heads)?,
        scores: half(search, shape.score_stride)?,
        owned: word(max_batch, shape.max_owned_blocks)?,
        owned_counts: word(max_batch, 1)?,
        last_visible: word(search, 1)?,
        pairs: sess.alloc_buffer(search * POOLS as usize * 8)?,
        all_pairs: sess.alloc_buffer(shape.dcp * search * POOLS as usize * 8)?,
        found: word(tokens, TOPK as usize)?,
        recent: word(tokens, c.window)?,
        expert_in: half(tokens, c.expert_dim)?,
        expert_out: half(tokens, c.expert_dim)?,
        route_ids: word(tokens, model.num_experts_per_tok)?,
        route_weights: word(tokens, model.num_experts_per_tok)?,
        route_logits: word(tokens, model.num_experts)?,
        gate_up: half(tokens, 2 * inner)?,
        inner: half(tokens, inner)?,
        ngram_rows: half(lookups, c.ngram.heads() * c.ngram.row_dim)?,
        ngram_kv: half(lookups, (streams + 1) * hidden)?,
        work: sess.alloc_buffer(WORK_BYTES)?,
    })
}
