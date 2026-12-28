// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A pass over all layers, and the interface that the engine drives it with.

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem::{self as ops_mem, stream_sync};
use onecat_ops::mhc as ops_mhc;
use onecat_ops::mla as ops_mla;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{Comm, DeviceMutPtr, OnecatStream, Session};

use crate::{GraphCaptureDims, ModelRunner, StepInput};

use super::ffn::Flow;
use super::{Hy4Rank, at, at_mut};

impl Hy4Rank {
    fn embed(&self, comm: Option<&Comm>, rows: i32, stream: OnecatStream) -> Result<()> {
        let s = &self.s;
        let ids = at(&self.step_io.d_token_ids, 0);
        self.embed
            .lookup(comm, ids, at_mut(&s.out, 0), rows, stream)?;
        ops_mhc::hc_init_fp32(
            at(&s.out, 0),
            at_mut(&s.streams, 0),
            at_mut(&s.pre, 0),
            rows,
            self.shape.hidden,
            stream,
        )
    }

    /// Logits of the rows in `wanted`, or of all.
    fn head(
        &self,
        sess: &Session,
        flow: &mut Flow,
        rows: i32,
        wanted: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        let (s, shape) = (&self.s, &self.shape);
        let (from, rows) = match wanted {
            Some([]) => return Ok(ptr::null()),
            Some(list) => {
                self.settle(flow, rows, stream)?;
                let ids = at_mut(&s.last_visible, 0);
                ops_mem::memcpy_h2d_slice_async(ids, list, stream)?;
                // The streams are FP32: twice as many FP16 numbers a row.
                ops_tensor::qpn_gather_rows_fp16(
                    at(&s.streams, 0),
                    at(&s.last_visible, 0),
                    at_mut(&s.gathered, 0),
                    list.len() as i32,
                    2 * shape.streams as i32 * shape.hidden,
                    stream,
                )?;
                (at(&s.gathered, 0), list.len() as i32)
            }
            None => (at(&s.streams, 0), rows),
        };
        let last = DeviceMutPtr::from_buf(&self.lm_head.d_last_hidden);
        self.read_streams(
            flow,
            &self.head_mix,
            self.final_norm,
            (from, last),
            rows,
            stream,
        )?;
        self.lm_head.project_and_local_argmax(
            sess,
            at(&self.lm_head.d_last_hidden, 0),
            rows,
            at_mut(&s.work, 0),
            s.work.len(),
            32,
            4096,
            stream,
        )?;
        Ok(self.lm_head.logits_ptr())
    }
}

impl ModelRunner for Hy4Rank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(n) = &mut self.ngram {
            n.prepare(input, input.num_tokens as usize, stream)?;
        }
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        let rows = dims.num_tokens;
        self.embed(comm, rows, stream)?;
        let window = self.cfg.window as i32;
        ops_mla::attn_recent_positions(
            at(&self.step_io.d_positions, 0),
            at_mut(&self.s.recent, 0),
            rows,
            (window, window),
            stream,
        )?;
        let (mut flow, mut lists_done) = (Flow::default(), false);
        for (l, (layer, cache)) in self.layers.iter().zip(&self.caches).enumerate() {
            if let Some(ngram) = &layer.ngram {
                self.settle(&mut flow, rows, stream)?;
                self.run_ngram(sess, l, ngram, rows, stream)?;
            }
            self.run_attention(
                sess,
                comm,
                &mut flow,
                (layer, cache),
                dims,
                lists_done,
                stream,
            )?;
            lists_done |= layer.attn.index.is_some();
            self.run_ffn(sess, comm, &mut flow, layer, rows, stream)?;
        }
        self.head(sess, &mut flow, rows, logit_token_indices, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let (dummy, block) = (self.shape.dummy_block, self.shape.block);
        let most = self.graph_max_kv_len();
        self.step_io
            .prepare_decode_graph_capture(bucket_size, dummy, block, 0, most, stream)
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(n) = &mut self.ngram {
            n.prepare(input, bucket_size, stream)?;
        }
        let (dummy, block) = (self.shape.dummy_block, self.shape.block);
        self.step_io
            .prepare_decode_graph_replay(input, bucket_size, dummy, block, 0, |s| s, stream)
    }

    fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head
            .reconcile_optional_packs_lockstep(sess, comm, stream)?;
        ops_linear::load_gemm_code(sess, stream)?;
        if let Some(c) = comm {
            let _ = self.lm_head.ensure_p2p_ll_ready(Some(c), false)?;
            // Sets the kernels up before the first exchange, in which a rank that loads would hold up one
            // that waits.
            let (read, join) = (Default::default(), Default::default());
            let _ = ops_mla::attn_mla_dcp_latent576_ll_fused(sess, c, &read, &join, stream);
            let _ = ops_mla::attn_mla_dcp_latent576_p2p(sess, c, &read, stream);
            c.barrier(stream)?;
        }
        stream_sync(stream)
    }

    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.sharded
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_raw(out_token_ids.cast::<c_void>()),
            self.lm_head.sharded,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    fn lm_head_max_full_logit_rows(&self) -> usize {
        self.lm_head.max_full_logit_rows()
    }

    fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head
            .gather_full_logits_range(comm, row_start, num_rows, stream)
    }

    fn graph_max_kv_len(&self) -> i32 {
        let cached = self.shape.kv_blocks * self.shape.block as usize;
        cached.min(self.shape.max_context as usize) as i32
    }

    fn usable_kv_blocks(&self) -> usize {
        self.shape.kv_blocks
    }

    /// No state is kept beside the caches, so any number of places would do.
    fn usable_gdn_slots(&self) -> usize {
        self.shape.places
    }

    fn accel_profile(&self) -> Option<&onecat_plan::AccelerationProfile> {
        Some(&self.accel)
    }
}
