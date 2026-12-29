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
use onecat_ops::{Comm, DeviceMutPtr, GraphCache, OnecatStream, Session};

use crate::blocks::SpecRoundHelpers;
use crate::{GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput, StepInput};

use super::ffn::Flow;
use super::ngram::Tokens;
use super::{Hy4Rank, at, at_mut};

impl Hy4Rank {
    /// The embedded words of the pass in `s.out`.
    fn words(&self, comm: Option<&Comm>, rows: i32, stream: OnecatStream) -> Result<()> {
        let ids = at(&self.step_io.d_token_ids, 0);
        self.embed
            .lookup(comm, ids, at_mut(&self.s.out, 0), rows, stream)
    }

    /// For debugging: the mean size of the streams, and the start of the last token's first one.
    fn trace(&self, flow: &mut Flow, what: &str, rows: i32, stream: OnecatStream) -> Result<()> {
        self.settle(flow, rows, stream)?;
        let hidden = self.shape.hidden as usize;
        let n = rows as usize * 4 * hidden;
        let x: Vec<f32> = ops_mem::read_device_vec(at(&self.s.streams, 0), n, stream)?;
        let size = |s: &[f32]| s.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        let mean = x.chunks_exact(hidden).map(size).sum::<f64>() / (rows as f64 * 4.0);
        let last = &x[(rows as usize - 1) * 4 * hidden..][..5];
        eprintln!(
            "HYTRACE rank {} {what} {mean:.4} {last:.4?}",
            self.shape.dcp_rank
        );
        Ok(())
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

    /// All layers and the logits of the rows in `logit_token_indices`, or of all.
    pub(super) fn pass(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.words(comm, dims.num_tokens, stream)?;
        self.pass_of_words(sess, comm, dims, logit_token_indices, stream)
    }

    fn pass_of_words(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        let (rows, s) = (dims.num_tokens, &self.s);
        ops_mhc::hc_init_fp32(
            at(&s.out, 0),
            at_mut(&s.streams, 0),
            at_mut(&s.pre, 0),
            rows,
            self.shape.hidden,
            stream,
        )?;
        let window = self.cfg.window as i32;
        ops_mla::attn_recent_positions(
            at(&self.step_io.d_positions, 0),
            at_mut(&self.s.recent, 0),
            rows,
            (window, window),
            stream,
        )?;
        let mut flow = Flow::new(comm);
        let mut lists_done = false;
        for (l, (layer, cache)) in self.layers.iter().zip(&self.caches).enumerate() {
            if let Some(ngram) = &layer.ngram {
                self.settle(&mut flow, rows, stream)?;
                self.run_ngram(sess, l, ngram, rows, stream)?;
            }
            let of_layer = (layer, cache);
            self.run_attention((sess, comm), &mut flow, of_layer, dims, lists_done, stream)?;
            let traced = logit_token_indices.is_some()
                && rows <= 64
                && std::env::var_os("ONECAT_HY4_TRACE").is_some();
            if traced {
                self.trace(&mut flow, &format!("L{l:02} after attention"), rows, stream)?;
            }
            if layer.attn.index.is_some() {
                lists_done = true;
                self.keep_picks(l, rows, logit_token_indices, stream)?;
            }
            self.run_ffn(sess, &mut flow, layer, rows, stream)?;
            if traced {
                self.trace(&mut flow, &format!("L{l:02} after block"), rows, stream)?;
            }
        }
        self.head(sess, &mut flow, rows, logit_token_indices, stream)
    }

    fn send_turns(&mut self, input: &StepInput, stream: OnecatStream) -> Result<()> {
        let (stands, less) = (input.mrope_positions.as_deref(), &input.rope_pos_deltas);
        self.turn(&Tokens::of(input), stands, less, stream)
    }

    /// Sends the rows of the rotation tables for the tokens of a pass.
    pub(super) fn turn(
        &mut self,
        step: &Tokens,
        stands: Option<&[[i32; 3]]>,
        less: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let tables = [
            (&self.sparse_rope, self.cfg.sparse_theta),
            (&self.window_rope, self.cfg.window_theta),
        ];
        self.turns.send(step, stands, less, tables, stream)
    }

    /// The longest cached context that a recorded graph takes.
    pub(super) fn graph_most(&self) -> i32 {
        let cached = self.shape.kv_blocks * self.shape.block as usize;
        cached.min(self.shape.max_context as usize) as i32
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
            n.prepare(&Tokens::of(input), input.num_tokens as usize, stream)?;
        }
        self.follow_step(input, stream)?;
        let rows = input.num_tokens as usize;
        self.windows.send_step(&self.caches, input, rows, stream)?;
        self.show(&input.vision_inputs)?;
        self.send_turns(input, stream)?;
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
        self.words(comm, dims.num_tokens, stream)?;
        self.paint(sess, comm, dims.num_tokens, stream)?;
        self.pass_of_words(sess, comm, dims, logit_token_indices, stream)
    }

    fn has_vision_tower(&self) -> bool {
        self.pictures.is_some()
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let (dummy, block) = (self.shape.dummy_block, self.shape.block);
        let most = self.graph_most();
        self.windows.send_nobody(bucket_size, stream)?;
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
        self.follow_step(input, stream)?;
        if let Some(n) = &mut self.ngram {
            n.prepare(&Tokens::of(input), bucket_size, stream)?;
        }
        self.windows
            .send_step(&self.caches, input, bucket_size, stream)?;
        self.send_turns(input, stream)?;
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
        self.graph_most()
    }

    fn usable_kv_blocks(&self) -> usize {
        self.shape.kv_blocks
    }

    /// The state of a request is what the layers with a window hold of it.
    fn usable_gdn_slots(&self) -> usize {
        self.windows.running
    }

    fn num_gdn_prefix_slots(&self) -> usize {
        self.windows.snapshots
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], _stream: OnecatStream) -> Result<()> {
        for &(from, to) in copies {
            self.windows.restore(from, to)?;
        }
        Ok(())
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], _stream: OnecatStream) -> Result<()> {
        for &(from, to) in copies {
            self.windows.save(from, to, None)?;
        }
        Ok(())
    }

    fn save_state_tails(&mut self, saves: &[(i32, i32, i32)], _stream: OnecatStream) -> Result<()> {
        for &(from, to, tokens) in saves {
            self.windows.save(from, to, Some(tokens.max(0) as usize))?;
        }
        Ok(())
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        self.windows.release(slots);
    }

    fn accel_profile(&self) -> Option<&onecat_plan::AccelerationProfile> {
        Some(&self.accel)
    }

    fn has_mtp(&self) -> bool {
        self.draft.is_some()
    }

    fn mtp_steps(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.steps)
    }

    fn mtp_max_batch(&self) -> usize {
        self.draft.as_ref().map_or(0, |d| d.seqs)
    }

    /// The block is causal, so a shorter one drafts the same tokens as the start of a long one.
    fn spec_capture_widths(&self) -> Vec<usize> {
        let most = self.mtp_steps();
        let shorter = [4, 2].into_iter().filter(|&k| k < most);
        std::iter::once(most)
            .filter(|&k| k > 0)
            .chain(shorter)
            .collect()
    }

    /// A round of one sequence asks for all drafts and then checks as many as the drafter is sure of.
    fn spec_capture_widths_for_bucket(&self, bucket: usize) -> Vec<usize> {
        if bucket > 1 {
            return self.spec_capture_widths();
        }
        let shorter = [5, 4, 3, 2, 1]
            .into_iter()
            .filter(|&k| k < self.mtp_steps());
        std::iter::once(self.mtp_steps()).chain(shorter).collect()
    }

    fn spec_widths_to_ask(&self, bucket: usize, recorded: Vec<usize>) -> Vec<usize> {
        match recorded.first() {
            Some(&most) if bucket == 1 => vec![most],
            _ => recorded,
        }
    }

    fn set_mtp_capture_width(&mut self, k: usize) {
        if let Some(d) = &mut self.draft {
            d.capture_steps = k.clamp(1, d.steps);
        }
    }

    fn prepare_mtp_draft_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.round_capture(bucket_size, stream).map(|_| ())
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.draft_recorded((sess, comm), self.round_dims(bucket_size), stream)
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.round_capture(bucket_size, stream).map(|_| ())
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let dims = self.round_dims(bucket_size);
        self.pass(sess, comm, dims, None, stream).map(|_| ())
    }

    fn prepare_mtp_sync_capture(
        &mut self,
        _sess: &Session,
        _bucket_size: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    /// The sync is a few copies, which run without a graph. A graph must not be empty.
    fn forward_mtp_sync_prepared(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mem::memset_async(at_mut(&self.lm_head.d_verify_tokens, 0), 0, 4, stream)
    }

    fn mtp_prefill_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        input: &StepInput,
        _sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.draft_prefill_sync(input, stream)
    }

    fn execute_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.draft_round((sess, comm), graph_cache, round, bucket_size, stream)
    }

    fn execute_mtp_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let k = sync.mtp_steps.max(0) as usize;
        let taken = |s| SpecRoundHelpers::clamped_accept_index(&sync.accept_indices, s, k);
        self.windows.end_round(taken)?;
        self.draft_sync(sync, stream)
    }
}
