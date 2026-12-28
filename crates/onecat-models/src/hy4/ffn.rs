// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! What a block reads from the streams and adds to them, and the feed-forward block.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatHcCollapseExpandDesc, OnecatHcMixesDesc,
    OnecatHcPlainStepDesc, OnecatMoeSigmoidTopkDesc, OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::blocks::moe_dispatch::MoeForwardArgs;
use crate::blocks::require_comm;

use super::weights::{Layer, Mix, Mlp};
use super::{Hy4Rank, at, at_mut};

/// Rows up to which a pass goes from block to block in two launches.
const SHORT_ROWS: i32 = 64;

/// What a pass carries from one block to the next.
#[derive(Default)]
pub(super) struct Flow {
    /// The norm of the block output in `s.out` that the streams do not have yet.
    to_add: Option<DevicePtr>,
    /// Which of the two buffers has the weights of that output.
    post: usize,
}

impl Hy4Rank {
    /// The next block's normed input, into `out`, and in `flow` the weights that its output gets. A short
    /// pass adds the output of the block before in the same launches.
    pub(super) fn read_streams(
        &self,
        flow: &mut Flow,
        mix: &Mix,
        norm: DevicePtr,
        (streams, out): (DevicePtr, DeviceMutPtr),
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let s = &self.s;
        let post = |i: usize| at_mut(&s.post[i], 0).as_typed_mut_ptr::<f32>();
        if rows <= SHORT_ROWS {
            let to_add = flow.to_add.take();
            ops_mhc::hc_plain_step_fp16(
                &OnecatHcPlainStepDesc {
                    block_out_fp16: to_add.map_or(ptr::null(), |_| s.out.as_ptr()),
                    out_norm_w_fp16: to_add.map_or(ptr::null(), |norm| norm.as_ptr()),
                    prev_post_fp32: post(flow.post).cast_const(),
                    streams_fp32: streams.as_typed_ptr::<f32>().cast_mut(),
                    fn_weight_fp16: mix.weight.as_ptr(),
                    scale_fp32: mix.scale.as_typed_ptr::<f32>(),
                    base_fp32: mix.base.as_typed_ptr::<f32>(),
                    in_norm_w_fp16: norm.as_ptr(),
                    out_fp16: out.as_mut_ptr(),
                    out_post_fp32: post(1 - flow.post),
                    sums_fp32: at_mut(&s.mixes, 0).as_typed_mut_ptr::<f32>(),
                    num_tokens: rows,
                    hidden_size: self.shape.hidden,
                    norm_eps: self.shape.eps,
                    hc_eps: self.cfg.stream_eps,
                },
                stream,
            )?;
            flow.post = 1 - flow.post;
            return Ok(());
        }
        self.settle(flow, rows, stream)?;
        ops_mhc::hc_mixes_collapse_norm_fp16(
            &OnecatHcMixesDesc {
                hidden_fp32: streams.as_typed_ptr::<f32>(),
                fn_weight_fp16: mix.weight.as_ptr(),
                scale_fp32: mix.scale.as_typed_ptr::<f32>(),
                base_fp32: mix.base.as_typed_ptr::<f32>(),
                out_pre_fp32: at_mut(&s.pre, 0).as_typed_mut_ptr::<f32>(),
                out_post_fp32: post(flow.post),
                out_comb_fp32: at_mut(&s.comb, 0).as_typed_mut_ptr::<f32>(),
                ws_mixes_fp32: at_mut(&s.mixes, 0).as_typed_mut_ptr::<f32>(),
                num_tokens: rows,
                hidden_size: self.shape.hidden,
                norm_eps: self.shape.eps,
                hc_eps: self.cfg.stream_eps,
                sinkhorn_iters: 1,
            },
            norm,
            out,
            stream,
        )
    }

    /// Sums `s.out` over the ranks. It is added to the streams when they are read next.
    pub(super) fn write_streams(
        &self,
        flow: &mut Flow,
        comm: Option<&Comm>,
        norm: DevicePtr,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let out = &self.s.out;
        if self.shape.tp > 1 {
            ops_comm::all_reduce(
                require_comm(comm, "Hy4 block output")?,
                at(out, 0),
                at_mut(out, 0),
                rows as usize * self.shape.hidden as usize,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        flow.to_add = Some(norm);
        Ok(())
    }

    /// Adds the output of the last block to the streams now, if that is still to be done.
    pub(super) fn settle(&self, flow: &mut Flow, rows: i32, stream: OnecatStream) -> Result<()> {
        let Some(norm) = flow.to_add.take() else {
            return Ok(());
        };
        let s = &self.s;
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: s.out.as_ptr(),
                weight: norm.as_ptr(),
                output: s.normed.as_mut_ptr(),
                num_tokens: rows,
                hidden_size: self.shape.hidden,
                eps: self.shape.eps,
                ..Default::default()
            },
            stream,
        )?;
        ops_mhc::hc_expand_fp32(
            &OnecatHcCollapseExpandDesc {
                block_out: s.normed.as_ptr(),
                hidden_inout_fp32: at_mut(&s.streams, 0).as_typed_mut_ptr::<f32>(),
                post_fp32: at(&s.post[flow.post], 0).as_typed_ptr::<f32>(),
                comb_fp32: at(&s.identity, 0).as_typed_ptr::<f32>(),
                num_tokens: rows,
                hidden_size: self.shape.hidden,
                ..Default::default()
            },
            stream,
        )
    }

    /// This rank's part of an MLP's output, into `s.out`.
    fn mlp(
        &self,
        sess: &Session,
        mlp: &Mlp,
        inner: i32,
        limit: f32,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let s = &self.s;
        let work = (s.work.as_mut_ptr(), s.work.len());
        let gate_up = s.gate_up.as_mut_ptr();
        mlp.gate_up.forward(
            sess,
            s.normed.as_ptr(),
            gate_up,
            rows,
            work.0,
            work.1,
            stream,
        )?;
        ops_norm::silu_and_mul_fp16(
            at(&s.gate_up, 0),
            at_mut(&s.inner, 0),
            rows,
            inner,
            limit,
            stream,
        )?;
        mlp.down.forward(
            sess,
            s.inner.as_ptr(),
            s.out.as_mut_ptr(),
            rows,
            work.0,
            work.1,
            stream,
        )
    }

    pub(super) fn run_ffn(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        flow: &mut Flow,
        layer: &Layer,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (s, shape) = (&self.s, &self.shape);
        let work = (s.work.as_mut_ptr(), s.work.len());
        let streams = (at(&s.streams, 0), at_mut(&s.normed, 0));
        self.read_streams(flow, &layer.ffn_mix, layer.ffn_norm, streams, rows, stream)?;
        let Some(moe) = &layer.experts else {
            self.mlp(sess, &layer.mlp, shape.dense_inner, 0.0, rows, stream)?;
            return self.write_streams(flow, comm, layer.ffn_out_norm, rows, stream);
        };
        self.mlp(sess, &layer.mlp, shape.shared_inner, 0.0, rows, stream)?;
        ops_norm::moe_gate_sigmoid_bias_topk_fp16(
            &OnecatMoeSigmoidTopkDesc {
                hidden_fp16: s.normed.as_ptr(),
                gate_weight_fp16: moe.router.as_ptr(),
                router_biases: moe.router_bias.as_typed_ptr::<f32>(),
                logits_scratch: at_mut(&s.route_logits, 0).as_typed_mut_ptr::<f32>(),
                out_topk_ids: at_mut(&s.route_ids, 0).as_typed_mut_ptr::<i32>(),
                out_topk_weights: at_mut(&s.route_weights, 0).as_typed_mut_ptr::<f32>(),
                num_tokens: rows,
                hidden_size: shape.hidden,
                num_experts: shape.experts,
                top_k: shape.active_experts,
                routed_scale: self.cfg.routed_scale,
                bias_on_logits: false,
                ..Default::default()
            },
            stream,
        )?;
        let into = s.expert_in.as_mut_ptr();
        moe.into
            .forward(sess, s.normed.as_ptr(), into, rows, work.0, work.1, stream)?;
        moe.experts.forward(
            sess,
            &MoeForwardArgs {
                hidden_states: at(&s.expert_in, 0),
                expert_ids: at(&s.route_ids, 0),
                expert_weights: at(&s.route_weights, 0),
                output: at_mut(&s.expert_out, 0),
                workspace: at_mut(&s.work, 0),
                workspace_bytes: s.work.len(),
                num_tokens: rows,
                top_k: shape.active_experts,
                swiglu_limit: self.cfg.swiglu_limit,
                ..Default::default()
            },
            stream,
        )?;
        // The way back to the full width is the same on every rank, so it can run on this rank's part of
        // the sum; one exchange then serves the routed experts and the shared one.
        let back = s.normed.as_mut_ptr();
        moe.out.forward(
            sess,
            s.expert_out.as_ptr(),
            back,
            rows,
            work.0,
            work.1,
            stream,
        )?;
        ops_norm::add_fp16(
            at(&s.out, 0),
            at(&s.normed, 0),
            at_mut(&s.out, 0),
            i64::from(rows) * i64::from(shape.hidden),
            stream,
        )?;
        self.write_streams(flow, comm, layer.ffn_out_norm, rows, stream)
    }
}
