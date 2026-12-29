// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The layers with a window in a long pass. Every rank works out the rows of all the pass's tokens anyway, so
//! with the few rows before the pass it takes its own heads by itself: no queries and no partial sums go
//! around, which was 18 MB each way between two ranks for 512 tokens.

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mla_window as ops_window;
use onecat_ops::{
    Comm, DeviceBuffer, OnecatDtype, OnecatMlaLatent576EarlierDesc, OnecatMlaLatent576WindowDesc,
    OnecatStream, Session,
};

use super::weights::Attention;
use super::{Cache, Hy4Rank, LATENT, NOPE, ROPE, ROW, at, at_mut};
use crate::GraphCaptureDims;

/// A block of the kernel takes four tokens of one request: below this many the ranks are faster together, and
/// so they are if the requests have only a few tokens each.
const ROWS: i32 = 65;
const ROWS_OF_A_REQUEST: i32 = 16;
/// Requests of such a pass.
const REQUESTS: usize = 16;

pub(super) struct Alone {
    /// The rows of the pass's tokens, normed and rotated: `[tokens, 576]`.
    pub(super) rows: DeviceBuffer,
    /// Those of each request before the pass: `[requests, window, 576]`.
    earlier: DeviceBuffer,
}

impl Alone {
    pub(super) fn new(sess: &Session, tokens: usize, window: usize) -> Result<Self> {
        let row = ROW as usize * 2;
        Ok(Self {
            rows: sess.alloc_buffer(tokens * row)?,
            earlier: sess.alloc_buffer(REQUESTS * window * row)?,
        })
    }
}

impl Hy4Rank {
    pub(super) fn takes_alone(&self, w: &Attention, dims: GraphCaptureDims) -> bool {
        let (rows, requests) = (dims.num_tokens, dims.num_seqs);
        w.heads == 16
            && rows >= ROWS
            && (1..=REQUESTS as i32).contains(&requests)
            && rows >= ROWS_OF_A_REQUEST * requests
    }

    /// Attention of this rank's heads over the last tokens, from `s.queries` and the rows in `alone.rows` to
    /// `s.latents`.
    pub(super) fn attend_alone(
        &self,
        comm: Option<&Comm>,
        w: &Attention,
        cache: &Cache,
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<()> {
        let (s, io, shape, alone, own) = (
            &self.s,
            &self.step_io,
            &self.shape,
            &self.alone,
            &self.windows,
        );
        let window = self.cfg.window as i32;
        let starts = at(&io.d_query_start_loc, 0).as_typed_ptr::<i32>();
        let positions = at(&io.d_positions, 0).as_typed_ptr::<i32>();
        if own.goes_on {
            let desc = OnecatMlaLatent576EarlierDesc {
                c_kv_cache_i8: cache.latent.as_ptr(),
                c_kv_scales_fp32: at(&cache.scales, 0).as_typed_ptr::<f32>(),
                k_rope_cache_fp16: cache.rope.as_ptr(),
                block_table: at(&own.table, 0).as_typed_ptr::<i32>(),
                token_to_row: at(&own.rows, 0).as_typed_ptr::<i32>(),
                query_start_loc: starts,
                positions,
                out_fp16: alone.earlier.as_mut_ptr(),
                num_seqs: dims.num_seqs,
                window,
                max_blocks_per_seq: own.stride as i32,
                block_size: shape.block,
                dcp_size: shape.dcp as i32,
                dcp_rank: shape.dcp_rank as i32,
                virtual_dummy_block: own.dummy_block,
            };
            ops_window::attn_mla_latent576_earlier_rows(&desc, stream)?;
            if let Some(comm) = comm.filter(|_| shape.dcp > 1) {
                // A row is one rank's and zero on the others.
                let all = (dims.num_seqs * window * ROW) as usize;
                let (from, to) = (at(&alone.earlier, 0), at_mut(&alone.earlier, 0));
                let half = OnecatDtype::ONECAT_DTYPE_FP16;
                ops_comm::all_reduce(comm, from, to, all, half, stream)?;
            }
        }
        debug_assert_eq!(LATENT + ROPE, ROW);
        let desc = OnecatMlaLatent576WindowDesc {
            q_fp16: s.queries.as_ptr(),
            rows_fp16: alone.rows.as_ptr(),
            earlier_fp16: alone.earlier.as_ptr(),
            attn_sink_fp32: w.sink.as_typed_ptr::<f32>(),
            out_fp16: s.latents.as_mut_ptr(),
            token_to_seq: at(&io.d_token_to_seq, 0).as_typed_ptr::<i32>(),
            query_start_loc: starts,
            positions,
            num_tokens: dims.num_tokens,
            num_q_heads: w.heads,
            window,
            softmax_scale: 1.0 / ((NOPE + ROPE) as f32).sqrt(),
        };
        ops_window::attn_mla_latent576_window(&desc, stream)
    }
}
