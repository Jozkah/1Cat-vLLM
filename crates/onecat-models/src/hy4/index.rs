// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which tokens a query of a sparse layer reads: those of its own pool and of the best 511 before it.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mla::{self as ops_mla, PooledIndexQueries};
use onecat_ops::{
    Comm, DevicePtr, OnecatDtype, OnecatMlaIndexInt8Desc, OnecatMlaTopkLocalDesc,
    OnecatPooledIndexKeysDesc, OnecatPooledIndexScoreDesc, OnecatStream, Session,
};

use crate::GraphCaptureDims;
use crate::blocks::require_comm;

use super::weights::Index;
use super::{Hy4Rank, IndexCache, POOLS, SEARCH_ROWS, TOPK, at, at_mut};

/// Rows from which on a pass is scored on the tensor cores.
const LONG_ROWS: usize = 24;

impl Hy4Rank {
    /// Keeps the keys of the step's tokens and leaves the list of every row in `s.found`. `lists_done`: an
    /// earlier layer of the step has written which blocks this rank holds.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_index(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        w: &Index,
        cache: &IndexCache,
        dims: GraphCaptureDims,
        lists_done: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (s, shape, c) = (&self.s, &self.shape, &self.cfg);
        let work = (s.work.as_mut_ptr(), s.work.len());
        let total = dims.num_tokens;
        let (heads, dim, pool) = (
            c.index_heads as i32,
            c.index_head_dim as i32,
            c.index_pool as i32,
        );
        let x = s.normed.as_ptr();
        w.key.forward(
            sess,
            x,
            s.index_key.as_mut_ptr(),
            total,
            work.0,
            work.1,
            stream,
        )?;
        w.query.forward(
            sess,
            s.q_latent.as_ptr(),
            s.index_query.as_mut_ptr(),
            total,
            work.0,
            work.1,
            stream,
        )?;
        w.head_weights.forward(
            sess,
            x,
            s.index_weights.as_mut_ptr(),
            total,
            work.0,
            work.1,
            stream,
        )?;

        let io = &self.step_io;
        let table = at(&io.d_block_table, 0).as_typed_ptr::<i32>();
        let rope = at(&self.sparse_rope, 0).as_typed_ptr::<f32>();
        ops_mla::attn_pooled_index_keys(
            &OnecatPooledIndexKeysDesc {
                k_raw_fp16: s.index_key.as_ptr(),
                k_norm_w_fp16: w.key_norm.as_ptr(),
                value_w_fp16: w.pool_value.as_ptr(),
                gate_w_fp16: w.pool_gate.as_ptr(),
                member_bias_fp16: w.pool_bias.as_ptr(),
                pool_norm_w_fp16: w.pool_norm.as_ptr(),
                cos_sin_cache: rope,
                token_keys_fp16: cache.tokens.as_mut_ptr(),
                pool_keys_i8: at_mut(&cache.pools, 0).as_typed_mut_ptr::<i8>(),
                pool_scales_fp32: at_mut(&cache.scales, 0).as_typed_mut_ptr::<f32>(),
                block_table: table,
                token_to_seq: at(&io.d_token_to_seq, 0).as_typed_ptr::<i32>(),
                positions: at(&io.d_positions, 0).as_typed_ptr::<i32>(),
                num_tokens: total,
                dim,
                pool,
                max_position: shape.max_position,
                max_blocks_per_seq: dims.max_blocks_per_seq,
                block_size: shape.block,
                dcp_size: shape.dcp as i32,
                dcp_rank: shape.dcp_rank as i32,
                virtual_dummy_block: shape.dummy_block,
                phys_dummy_block: shape.phys_dummy_block,
                norm_eps: shape.eps,
            },
            stream,
        )?;

        let weight_scale = 1.0 / ((heads * dim) as f32).sqrt();
        for first in (0..total as usize).step_by(SEARCH_ROWS) {
            let rows = SEARCH_ROWS.min(total as usize - first);
            let t2s = at(&io.d_token_to_seq, first * 4).as_typed_ptr::<i32>();
            let positions = at(&io.d_positions, first * 4);
            let queries = at_mut(&s.index_query, first * (heads * dim) as usize * 2);
            let weights = at(&s.index_weights, first * heads as usize * 2);
            let owned_lb = at_mut(&s.owned, 0).as_typed_mut_ptr::<i32>();
            let owned_counts = at_mut(&s.owned_counts, 0).as_typed_mut_ptr::<i32>();
            let known = lists_done || first > 0;
            if total as usize >= LONG_ROWS {
                // Tensor cores, on queries that are rotated first.
                ops_mla::attn_pooled_index_queries(
                    &PooledIndexQueries {
                        q_inout: queries,
                        weights,
                        out_weights: at_mut(&s.index_weights_f32, 0),
                        out_last_visible: at_mut(&s.last_visible, 0),
                        cos_sin: at(&self.sparse_rope, 0),
                        positions,
                        rows: rows as i32,
                        heads,
                        pool,
                        max_position: shape.max_position,
                        weight_scale,
                    },
                    stream,
                )?;
                ops_mla::attn_mla_index_score_int8_dcp(
                    sess,
                    &OnecatMlaIndexInt8Desc {
                        q_idx_fp16: queries.as_ptr(),
                        k_idx_cache_i8: cache.pools.as_ptr(),
                        k_idx_scales_fp32: at(&cache.scales, 0).as_typed_ptr::<f32>(),
                        q_weights_fp32: at(&s.index_weights_f32, 0).as_typed_ptr::<f32>(),
                        block_table: table,
                        token_to_seq: t2s,
                        positions: at(&s.last_visible, 0).as_typed_ptr::<i32>(),
                        out_scores_fp16: s.scores.as_mut_ptr(),
                        out_owned_lb: owned_lb,
                        out_owned_counts: owned_counts,
                        num_seqs: dims.num_seqs,
                        num_rows: rows as i32,
                        idx_heads: heads,
                        page_size_comp: shape.block / pool,
                        max_blocks_per_seq: dims.max_blocks_per_seq,
                        max_owned_blocks: shape.max_owned_blocks as i32,
                        ratio: pool,
                        max_comp_len: (dims.max_kv_len + pool - 1) / pool,
                        score_stride: shape.score_stride as i32,
                        dcp_size: shape.dcp as i32,
                        dcp_rank: shape.dcp_rank as i32,
                        virtual_dummy_block: shape.dummy_block,
                        phys_dummy_block: shape.phys_dummy_block,
                        q_is_ag_layout: if known { 0x10 } else { 0 },
                        ..Default::default()
                    },
                    stream,
                )?;
            } else {
                ops_mla::attn_pooled_index_score(
                    &OnecatPooledIndexScoreDesc {
                        q_fp16: queries.as_ptr(),
                        weights_fp16: weights.as_ptr(),
                        cos_sin_cache: rope,
                        pool_keys_i8: at(&cache.pools, 0).as_typed_ptr::<i8>(),
                        pool_scales_fp32: at(&cache.scales, 0).as_typed_ptr::<f32>(),
                        block_table: table,
                        token_to_seq: t2s,
                        positions: positions.as_typed_ptr::<i32>(),
                        seq_lens: at(&io.d_seq_lens, 0).as_typed_ptr::<i32>(),
                        owned_lb,
                        owned_counts,
                        out_scores_fp16: s.scores.as_mut_ptr(),
                        out_last_visible: at_mut(&s.last_visible, 0).as_typed_mut_ptr::<i32>(),
                        num_rows: rows as i32,
                        num_seqs: dims.num_seqs,
                        heads,
                        dim,
                        pool,
                        max_position: shape.max_position,
                        max_blocks_per_seq: dims.max_blocks_per_seq,
                        max_owned_blocks: shape.max_owned_blocks as i32,
                        block_size: shape.block,
                        score_stride: shape.score_stride as i32,
                        dcp_size: shape.dcp as i32,
                        dcp_rank: shape.dcp_rank as i32,
                        virtual_dummy_block: shape.dummy_block,
                        phys_dummy_block: shape.phys_dummy_block,
                        reuse_owned: i32::from(known),
                        weight_scale,
                    },
                    stream,
                )?;
            }
            ops_mla::attn_mla_index_topk_local(
                &OnecatMlaTopkLocalDesc {
                    scores_fp16: s.scores.as_ptr(),
                    token_to_seq: t2s,
                    positions: at(&s.last_visible, 0).as_typed_ptr::<i32>(),
                    owned_lb: at(&s.owned, 0).as_typed_ptr::<i32>(),
                    owned_counts: at(&s.owned_counts, 0).as_typed_ptr::<i32>(),
                    out_pairs_u64: at_mut(&s.pairs, 0).as_typed_mut_ptr::<u64>(),
                    num_rows: rows as i32,
                    score_stride: shape.score_stride as i32,
                    max_owned_blocks: shape.max_owned_blocks as i32,
                    page_size_comp: shape.block / pool,
                    ratio: pool,
                    elem_group_size: 1,
                    topk: POOLS,
                    ..Default::default()
                },
                stream,
            )?;
            let pairs: DevicePtr = if shape.dcp > 1 {
                ops_comm::all_gather(
                    require_comm(comm, "Hy4 index pairs")?,
                    at(&s.pairs, 0),
                    at_mut(&s.all_pairs, 0),
                    rows * POOLS as usize * 8,
                    OnecatDtype::ONECAT_DTYPE_UINT8,
                    stream,
                )?;
                at(&s.all_pairs, 0)
            } else {
                at(&s.pairs, 0)
            };
            ops_mla::attn_pooled_index_select(
                pairs,
                positions,
                at_mut(&s.found, first * TOPK as usize * 4),
                rows as i32,
                (shape.dcp as i32, POOLS),
                (pool, TOPK),
                stream,
            )?;
        }
        Ok(())
    }
}
