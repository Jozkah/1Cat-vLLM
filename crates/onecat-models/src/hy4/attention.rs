// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The attention block. Every rank has a quarter of the heads and of the cached blocks: the ranks
//! exchange queries, each reads its own blocks for all heads, and they send the partial sums back.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16StridedBatchedDesc,
    OnecatMlaDcpCombineDesc, OnecatMlaDcpLatent576AttnDesc, OnecatMlaLatent576PrepDesc,
    OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::GraphCaptureDims;
use crate::blocks::require_comm;

use super::dense::Dense;
use super::ffn::Flow;
use super::short::{self, As};
use super::weights::{Attention, Layer, Queries};
use super::{Cache, EXCHANGE_ROWS, Hy4Rank, LATENT, NOPE, ROPE, ROW, TOPK, VALUE, at, at_mut};

/// Up to so many tokens the queries, the reading and the sums go in one trip, and from so many on a
/// rank writes its sums straight into the memory of the others.
const ONE_TRIP_ROWS: i32 = 20;
const DIRECT_ROWS: usize = 40;

/// Which tokens the rows of a pass read.
#[derive(Clone, Copy)]
pub(super) enum Reads {
    /// Those that the index picks.
    Picked,
    /// The last ones.
    Near,
    /// These, and how many places a row has for them.
    Listed(DevicePtr, i32),
}

/// A block table, the row of it that every token reads, and the block that stands for none.
struct Places {
    table: DevicePtr,
    rows: DevicePtr,
    stride: i32,
    dummy: i32,
    phys_dummy: i32,
}

impl Hy4Rank {
    pub(super) fn run_attention(
        &self,
        ranks: (&Session, Option<&Comm>),
        flow: &mut Flow,
        (layer, cache): (&Layer, &Cache),
        dims: GraphCaptureDims,
        lists_done: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (s, w) = (&self.s, &layer.attn);
        let streams = (at(&s.streams, 0), at_mut(&s.normed, 0));
        let (mix, rows) = (&layer.attn_mix, dims.num_tokens);
        self.read_streams(flow, mix, layer.attn_norm, streams, rows, stream)?;
        let reads = if w.index.is_some() {
            Reads::Picked
        } else {
            Reads::Near
        };
        self.attention(ranks, w, cache, reads, dims, lists_done, stream)?;
        self.write_streams(flow, w.out_norm, rows, stream)
    }

    /// This rank's part of the block's output, into `s.out`, from the normed input in `s.normed`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention(
        &self,
        (sess, comm): (&Session, Option<&Comm>),
        w: &Attention,
        cache: &Cache,
        reads: Reads,
        dims: GraphCaptureDims,
        lists_done: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (s, rows) = (&self.s, dims.num_tokens);
        let x = at(&s.normed, 0);
        // The two or four projections of the block's input, and its gate.
        let mut ways = vec![
            (&w.q_a, at_mut(&s.q_latent, 0), As::Fp16),
            (&w.kv_a, at_mut(&s.kv, 0), As::Fp16),
            (&w.gate, at_mut(&s.gate, 0), As::Fp16),
        ];
        if let Some(index) = &w.index {
            ways.push((&index.key, at_mut(&s.index_key, 0), As::Fp16));
            let weights = at_mut(&s.index_weights, 0);
            ways.push((&index.head_weights, weights, As::Fp16));
        }
        self.products(sess, x, &ways, rows, stream)?;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: s.q_latent.as_ptr(),
                weight: w.q_norm.as_ptr(),
                output: s.q_latent.as_mut_ptr(),
                num_tokens: rows,
                hidden_size: self.shape.q_rank,
                eps: self.shape.eps,
                ..Default::default()
            },
            stream,
        )?;
        // Those of the normed query latent.
        let mut ways = vec![match &w.queries {
            Queries::Twice { q_b, .. } => (q_b, at_mut(&s.heads, 0), As::Fp16),
            Queries::Whole(whole) => (whole, at_mut(&s.queries, 0), As::Fp16),
        }];
        if let Some(index) = &w.index {
            ways.push((&index.query, at_mut(&s.index_query, 0), As::Fp16));
        }
        self.products(sess, at(&s.q_latent, 0), &ways, rows, stream)?;
        // In a short pass the rows can wait for the launch that sends the queries around.
        let mut keep = self.keep_rows(w, cache, dims);
        let alone = matches!(reads, Reads::Near) && self.takes_alone(w, dims);
        if alone {
            keep.kv_normed_out_fp16 = self.alone.rows.as_mut_ptr();
        }
        let one_trip = self.one_trip(comm, w.heads, rows);
        let later = one_trip.is_some() && matches!(w.queries, Queries::Whole(_));
        if !later {
            ops_mla::attn_mla_latent576_prep_fp16(&keep, stream)?;
        }
        if let Queries::Twice { w_uk, .. } = w.queries {
            self.by_head(
                sess,
                (at(&s.heads, 0), NOPE + ROPE, NOPE),
                w_uk,
                (at_mut(&s.queries, 0), ROW, LATENT),
                (w.heads, rows),
                stream,
            )?;
        }

        if alone {
            self.attend_alone(comm, w, cache, dims, stream)?;
        } else {
            let list = match (reads, &w.index, &cache.index) {
                (Reads::Listed(tokens, places), _, _) => (tokens, places),
                (Reads::Near, _, _) => (at(&s.recent, 0), self.cfg.window as i32),
                (Reads::Picked, Some(index), Some(keys)) => {
                    self.run_index(sess, comm, index, keys, dims, lists_done, stream)?;
                    (at(&s.found, 0), TOPK)
                }
                _ => bail!("nothing says which tokens the block reads"),
            };
            let later = later.then_some(&keep);
            self.attend(sess, (comm, one_trip, later), w, cache, list, dims, stream)?;
        }

        let (values, gate) = (at_mut(&s.heads, 0), at(&s.gate, 0));
        let short = ops_mla::attn_head_values_gated_fp16(
            (at(&s.latents, 0), w.w_uv, gate),
            values,
            (rows, w.heads),
            (VALUE, LATENT),
            stream,
        )?;
        if !short {
            self.by_head(
                sess,
                (at(&s.latents, 0), LATENT, LATENT),
                w.w_uv,
                (values, VALUE, VALUE),
                (w.heads, rows),
                stream,
            )?;
            let all = i64::from(rows) * i64::from(w.heads * VALUE);
            ops_norm::sigmoid_mul_fp16(at(&s.heads, 0), gate, values, all, stream)?;
        }
        let (from, to) = (at(&s.heads, 0), at_mut(&s.out, 0));
        self.products(sess, from, &[(&w.out, to, As::Fp16)], rows, stream)
    }

    /// `x` times each of the matrices, in a short pass in one launch.
    pub(super) fn products(
        &self,
        sess: &Session,
        x: DevicePtr,
        ways: &[(&Dense, DeviceMutPtr, As)],
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if short::below(x, ways, rows, stream)? {
            return Ok(());
        }
        for &(w, out, _) in ways {
            w.forward(sess, x, out, rows, &self.s.work, stream)?;
        }
        Ok(())
    }

    /// The ranks if a pass can send its queries around, read, and get the sums back in one go. All ranks
    /// take the same way, since they see the same sizes.
    fn one_trip<'c>(&self, comm: Option<&'c Comm>, heads: i32, rows: i32) -> Option<&'c Comm> {
        let fits = self.shape.dcp == 4 && rows <= ONE_TRIP_ROWS && matches!(heads, 8 | 16);
        comm.filter(|c| fits && c.has_nvlink_p2p())
    }

    /// Which blocks the tokens of a pass have in the caches of a layer.
    fn places(&self, w: &Attention, dims: GraphCaptureDims) -> Places {
        let (io, shape, own) = (&self.step_io, &self.shape, &self.windows);
        if w.sparse {
            Places {
                table: at(&io.d_block_table, 0),
                rows: at(&io.d_token_to_seq, 0),
                stride: dims.max_blocks_per_seq,
                dummy: shape.dummy_block,
                phys_dummy: shape.phys_dummy_block,
            }
        } else {
            Places {
                table: at(&own.table, 0),
                rows: at(&own.rows, 0),
                stride: own.stride as i32,
                dummy: own.dummy_block,
                phys_dummy: own.phys_dummy_block,
            }
        }
    }

    /// What rotates the queries' rope part into place, and norms and stores the rows of the step's tokens.
    fn keep_rows(
        &self,
        w: &Attention,
        cache: &Cache,
        dims: GraphCaptureDims,
    ) -> OnecatMlaLatent576PrepDesc {
        let (s, shape, io) = (&self.s, &self.shape, &self.step_io);
        let of = self.places(w, dims);
        let rope = if w.sparse {
            &self.sparse_rope
        } else {
            &self.window_rope
        };
        let (given, stride, offset, halves) = match w.queries {
            Queries::Twice { .. } => (&s.heads, NOPE + ROPE, NOPE, 0),
            Queries::Whole(_) => (&s.queries, ROW, LATENT, 1),
        };
        OnecatMlaLatent576PrepDesc {
            q_rope_in_fp16: given.as_ptr(),
            q_rope_out_fp16: s.queries.as_mut_ptr(),
            kv_a_raw_fp16: s.kv.as_ptr(),
            kv_norm_w_fp16: w.kv_norm.as_ptr(),
            c_kv_cache_i8: cache.latent.as_mut_ptr(),
            c_kv_scales_fp32: at_mut(&cache.scales, 0).as_typed_mut_ptr::<f32>(),
            k_rope_cache_fp16: cache.rope.as_mut_ptr(),
            cos_sin_cache: at(rope, 0).as_typed_ptr::<f32>(),
            block_table: of.table.as_typed_ptr::<i32>(),
            token_to_seq: of.rows.as_typed_ptr::<i32>(),
            positions: at(&io.d_positions, 0).as_typed_ptr::<i32>(),
            rope_rows: self.turns.of_tokens().as_typed_ptr::<i32>(),
            num_tokens: dims.num_tokens,
            num_q_heads: w.heads,
            q_in_stride: stride,
            q_in_offset: offset,
            q_in_halves: halves,
            q_out_stride: ROW,
            q_out_offset: LATENT,
            max_position: self.turns.all(),
            max_blocks_per_seq: of.stride,
            block_size: shape.block,
            dcp_size: shape.dcp as i32,
            dcp_rank: shape.dcp_rank as i32,
            virtual_dummy_block: of.dummy,
            phys_dummy_block: of.phys_dummy,
            write_paged: 1,
            norm_eps: shape.eps,
            ..Default::default()
        }
    }

    /// Multiplies each head's numbers by a matrix of its own. `from` and `to`: where, the numbers from one
    /// head to the next, and how many of them the matrix takes or gives.
    fn by_head(
        &self,
        sess: &Session,
        from: (DevicePtr, i32, i32),
        weight: DevicePtr,
        to: (onecat_ops::DeviceMutPtr, i32, i32),
        (heads, rows): (i32, i32),
        stream: OnecatStream,
    ) -> Result<()> {
        ops_linear::gemm_fp16_strided_batched(
            sess,
            &OnecatGemmFp16StridedBatchedDesc {
                a: from.0.as_ptr(),
                b: weight.as_ptr(),
                c: to.0.as_mut_ptr(),
                stride_a: i64::from(from.1),
                stride_b: i64::from(from.2) * i64::from(to.2),
                stride_c: i64::from(to.1),
                m: rows,
                n: to.2,
                k: from.2,
                lda: heads * from.1,
                ldb: from.2,
                ldc: heads * to.1,
                batch_count: heads,
                alpha: 1.0,
                beta: 0.0,
            },
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        sess: &Session,
        (comm, one_trip, keep): (
            Option<&Comm>,
            Option<&Comm>,
            Option<&OnecatMlaLatent576PrepDesc>,
        ),
        w: &Attention,
        cache: &Cache,
        (list, topk): (DevicePtr, i32),
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<()> {
        let (s, shape, io) = (&self.s, &self.shape, &self.step_io);
        let of = self.places(w, dims);
        let (total, heads, ranks) = (dims.num_tokens as usize, w.heads as usize, shape.dcp);
        let query = heads * ROW as usize;
        let value = heads * LATENT as usize;
        // Where the ranks write into each other's memory, every slice of the exchange has the size of a full one.
        let full_sums = (EXCHANGE_ROWS.min(self.shape.step_rows) * value * 2).next_multiple_of(256);
        let full_part =
            full_sums + (EXCHANGE_ROWS.min(self.shape.step_rows) * heads * 4).next_multiple_of(256);
        for first in (0..total).step_by(EXCHANGE_ROWS) {
            let rows = EXCHANGE_ROWS.min(total - first);
            let mine = at(&s.queries, first * query * 2);
            let linked = comm.filter(|c| ranks == 4 && c.has_nvlink_p2p());
            let direct = linked.filter(|_| rows >= DIRECT_ROWS && matches!(heads, 8 | 16));
            let (sums, part) = if direct.is_some() {
                (full_sums, full_part)
            } else {
                let sums = (rows * value * 2).next_multiple_of(256);
                (sums, sums + (rows * heads * 4).next_multiple_of(256))
            };
            let read = |queries: DevicePtr, into: &DeviceBuffer| OnecatMlaDcpLatent576AttnDesc {
                q_fp16: queries.as_ptr(),
                c_kv_cache_i8: at(&cache.latent, 0).as_typed_ptr::<i8>().cast(),
                c_kv_scales_fp32: at(&cache.scales, 0).as_typed_ptr::<f32>(),
                k_rope_cache_fp16: cache.rope.as_ptr(),
                block_table: of.table.as_typed_ptr::<i32>(),
                token_to_seq: of.rows.byte_add(first * 4).as_typed_ptr::<i32>(),
                query_start_loc: at(&io.d_query_start_loc, 0).as_typed_ptr::<i32>(),
                positions: at(&io.d_positions, 0).as_typed_ptr::<i32>(),
                topk_indices: list
                    .byte_add(first * topk as usize * 4)
                    .as_typed_ptr::<i32>(),
                out_local_fp16: into.as_mut_ptr(),
                lse_local_fp32: at_mut(into, sums).as_typed_mut_ptr::<f32>(),
                workspace: s.work.as_mut_ptr(),
                workspace_bytes: s.work.len(),
                peer_stride_bytes: part as i64,
                num_tokens: rows as i32,
                token_offset: first as i32,
                local_q_heads: w.heads,
                max_blocks_per_seq: of.stride,
                block_size: shape.block,
                topk,
                dcp_size: ranks as i32,
                dcp_rank: shape.dcp_rank as i32,
                virtual_dummy_block: of.dummy,
                phys_dummy_block: of.phys_dummy,
                softmax_scale: 1.0 / ((NOPE + ROPE) as f32).sqrt(),
                ..Default::default()
            };
            let join = |parts: &DeviceBuffer| OnecatMlaDcpCombineDesc {
                out_partials_fp16: parts.as_ptr(),
                lse_partials_fp32: at(parts, sums).as_typed_ptr::<f32>(),
                attn_sink_fp32: w.sink.as_typed_ptr::<f32>(),
                out_fp16: at_mut(&s.latents, first * value * 2).as_mut_ptr(),
                peer_stride_bytes: part as i64,
                num_tokens: rows as i32,
                num_q_heads: w.heads,
                head_dim: LATENT,
                num_shards: ranks as i32,
                max_position: shape.max_position,
                // Head after head in every row; the default puts 16 heads into two groups of all rows.
                group2_layout: 0,
                ..Default::default()
            };
            let own = at(&s.queries, 0);
            if let Some(c) = one_trip {
                let (read, join) = (read(own, &s.received), join(&s.received));
                ops_mla::attn_mla_latent576_one_trip(sess, c, keep, &read, &join, stream)?;
                return Ok(());
            }
            if let Some(c) = direct {
                let read = read(own, &s.received);
                ops_mla::attn_mla_dcp_latent576_p2p(sess, c, &read, stream)?;
                ops_mla::attn_mla_dcp_combine_invrope(&join(&s.received), stream)?;
                continue;
            }
            let queries = if ranks > 1 {
                ops_comm::all_gather(
                    require_comm(comm, "Hy4 queries")?,
                    mine,
                    at_mut(&s.gathered, 0),
                    rows * query,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
                at(&s.gathered, 0)
            } else {
                mine
            };
            ops_mla::attn_mla_dcp_latent576(sess, &read(queries, &s.partial), stream)?;
            let parts = if ranks > 1 {
                ops_comm::all_to_all(
                    require_comm(comm, "Hy4 partial sums")?,
                    at(&s.partial, 0),
                    at_mut(&s.received, 0),
                    part / 2,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
                &s.received
            } else {
                &s.partial
            };
            ops_mla::attn_mla_dcp_combine_invrope(&join(parts), stream)?;
        }
        Ok(())
    }
}
