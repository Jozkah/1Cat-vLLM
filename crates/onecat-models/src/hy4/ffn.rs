// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! What a block reads from the streams and adds to them, and the feed-forward block.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatHcCollapseExpandDesc,
    OnecatHcMixesDesc, OnecatHcPlainStepDesc, OnecatHcTransitionDesc, OnecatMoeSigmoidTopkDesc,
    OnecatRmsNormDesc, OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::moe_dispatch::MoeForwardArgs;
use crate::blocks::require_comm;

use super::dense::Dense;
use super::short::{self, As};
use super::weights::{Layer, Mix, Mlp};
use super::{Hy4Rank, at, at_mut};

/// Rows up to which a pass goes from block to block in two launches.
const SHORT_ROWS: i32 = 64;

/// Rows up to which the ranks add up their parts of a block's output on the way to the next block.
const MEET_ROWS: i32 = 8;

/// Rows from which the router's scores are a product of their own: the kernel that also picks the experts reads
/// the weights again for every 8 rows, 1.5 ms for 4,096 of them against 0.3 ms.
const ROUTER_ROWS: i32 = 128;

/// What a pass carries from one block to the next.
#[derive(Default)]
pub(super) struct Flow<'c> {
    comm: Option<&'c Comm>,
    /// The norm of the block output in `s.out` that the streams do not have yet.
    to_add: Option<DevicePtr>,
    /// Every rank still has its own part of that output.
    in_parts: bool,
    /// Which of the two buffers has the weights of that output.
    post: usize,
}

impl<'c> Flow<'c> {
    pub(super) fn new(comm: Option<&'c Comm>) -> Self {
        Self {
            comm,
            ..Self::default()
        }
    }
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
            let step = OnecatHcPlainStepDesc {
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
            };
            if flow.in_parts {
                let comm = require_comm(flow.comm, "Hy4 block output")?;
                if !ops_mhc::hc_plain_meet_step_fp16(comm, &step, stream)? {
                    self.add_parts(flow, rows, stream)?;
                    ops_mhc::hc_plain_step_fp16(&step, stream)?;
                }
                flow.in_parts = false;
            } else {
                ops_mhc::hc_plain_step_fp16(&step, stream)?;
            }
            flow.post = 1 - flow.post;
            return Ok(());
        }
        self.add_parts(flow, rows, stream)?;
        let Some(to_add) = flow.to_add.take() else {
            return ops_mhc::hc_mixes_collapse_norm_fp16(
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
            );
        };
        // The streams of a long pass are far larger than any cache: one launch adds the output to them and
        // works out the next weights as it goes through them.
        self.norm_out(to_add, rows, stream)?;
        ops_mhc::hc_expand_and_mixes_fp32(
            &OnecatHcTransitionDesc {
                prev_block_out: s.normed.as_ptr(),
                hidden_inout_fp32: streams.as_typed_ptr::<f32>().cast_mut(),
                prev_post_fp32: post(flow.post).cast_const(),
                prev_comb_fp32: at(&s.identity, 0).as_typed_ptr::<f32>(),
                next_fn_weight_fp16: mix.weight.as_ptr(),
                next_scale_fp32: mix.scale.as_typed_ptr::<f32>(),
                next_base_fp32: mix.base.as_typed_ptr::<f32>(),
                out_pre_fp32: at_mut(&s.pre, 0).as_typed_mut_ptr::<f32>(),
                out_post_fp32: post(1 - flow.post),
                out_comb_fp32: at_mut(&s.comb, 0).as_typed_mut_ptr::<f32>(),
                ws_mixes_fp32: at_mut(&s.mixes, 0).as_typed_mut_ptr::<f32>(),
                num_tokens: rows,
                hidden_size: self.shape.hidden,
                norm_eps: self.shape.eps,
                hc_eps: self.cfg.stream_eps,
                sinkhorn_iters: 1,
                ..Default::default()
            },
            stream,
        )?;
        flow.post = 1 - flow.post;
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: streams.as_typed_ptr::<f32>(),
                pre_fp32: at(&s.pre, 0).as_typed_ptr::<f32>(),
                norm_w_fp16: norm.as_ptr(),
                out_fp16: out.as_mut_ptr(),
                num_tokens: rows,
                hidden_size: self.shape.hidden,
                eps: self.shape.eps,
                ..Default::default()
            },
            stream,
        )
    }

    /// Notes that `s.out` has this rank's part of a block's output. It is added up and to the streams when
    /// they are read next; a long pass adds it up now.
    pub(super) fn write_streams(
        &self,
        flow: &mut Flow,
        norm: DevicePtr,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        flow.to_add = Some(norm);
        flow.in_parts = self.shape.tp > 1;
        if rows > MEET_ROWS {
            self.add_parts(flow, rows, stream)?;
        }
        Ok(())
    }

    /// Sums `s.out` over the ranks, if that is still to be done.
    fn add_parts(&self, flow: &mut Flow, rows: i32, stream: OnecatStream) -> Result<()> {
        if !std::mem::take(&mut flow.in_parts) {
            return Ok(());
        }
        let out = &self.s.out;
        ops_comm::all_reduce(
            require_comm(flow.comm, "Hy4 block output")?,
            at(out, 0),
            at_mut(out, 0),
            rows as usize * self.shape.hidden as usize,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }

    /// Adds the output of the last block to the streams now, if that is still to be done.
    pub(super) fn settle(&self, flow: &mut Flow, rows: i32, stream: OnecatStream) -> Result<()> {
        self.add_parts(flow, rows, stream)?;
        let Some(norm) = flow.to_add.take() else {
            return Ok(());
        };
        self.norm_out(norm, rows, stream)?;
        let s = &self.s;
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

    /// A block's output with the norm behind the block, into `s.normed`.
    fn norm_out(&self, norm: DevicePtr, rows: i32, stream: OnecatStream) -> Result<()> {
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.s.out.as_ptr(),
                weight: norm.as_ptr(),
                output: self.s.normed.as_mut_ptr(),
                num_tokens: rows,
                hidden_size: self.shape.hidden,
                eps: self.shape.eps,
                ..Default::default()
            },
            stream,
        )
    }

    /// The gated activation of `s.gate_up`, into `s.inner`.
    fn gated(&self, inner: i32, rows: i32, stream: OnecatStream) -> Result<()> {
        let (from, to) = (at(&self.s.gate_up, 0), at_mut(&self.s.inner, 0));
        ops_norm::silu_and_mul_fp16(from, to, rows, inner, 0.0, stream)
    }

    /// This rank's part of an MLP's output, into `s.out`.
    pub(super) fn mlp(
        &self,
        sess: &Session,
        mlp: &Mlp,
        inner: i32,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let s = &self.s;
        let (x, both) = (at(&s.normed, 0), at_mut(&s.gate_up, 0));
        let gated = (&mlp.gate_up, at_mut(&s.inner, 0), As::Gated);
        if !short::below(x, &[gated], rows, stream)? {
            let gate_up = [(&mlp.gate_up, both, As::Fp16)];
            self.products(sess, x, &gate_up, rows, stream)?;
            self.gated(inner, rows, stream)?;
        }
        let down = [(&mlp.down, at_mut(&s.out, 0), As::Fp16)];
        self.products(sess, at(&s.inner, 0), &down, rows, stream)
    }

    pub(super) fn run_ffn(
        &self,
        sess: &Session,
        flow: &mut Flow,
        layer: &Layer,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (s, shape) = (&self.s, &self.shape);
        let streams = (at(&s.streams, 0), at_mut(&s.normed, 0));
        self.read_streams(flow, &layer.ffn_mix, layer.ffn_norm, streams, rows, stream)?;
        let Some(moe) = &layer.experts else {
            self.mlp(sess, &layer.mlp, shape.dense_inner, rows, stream)?;
            return self.write_streams(flow, layer.ffn_out_norm, rows, stream);
        };
        let x = at(&s.normed, 0);
        let mut route = OnecatMoeSigmoidTopkDesc {
            hidden_fp16: x.as_ptr(),
            router_biases: moe.router_bias.as_typed_ptr::<f32>(),
            out_topk_ids: at_mut(&s.route_ids, 0).as_typed_mut_ptr::<i32>(),
            out_topk_weights: at_mut(&s.route_weights, 0).as_typed_mut_ptr::<f32>(),
            num_tokens: rows,
            hidden_size: shape.hidden,
            num_experts: shape.experts,
            top_k: shape.active_experts,
            routed_scale: self.cfg.routed_scale,
            bias_on_logits: false,
            ..Default::default()
        };
        let gate_up = &layer.mlp.gate_up;
        let shared = if gate_up.is_int8() {
            (gate_up, at_mut(&s.inner, 0), As::Gated)
        } else {
            (gate_up, at_mut(&s.gate_up, 0), As::Fp16)
        };
        let ways = [
            (&moe.router, at_mut(&s.route_logits, 0), As::Fp32),
            (&moe.into, at_mut(&s.expert_in, 0), As::Fp16),
            shared,
        ];
        let short = short::below(x, &ways, rows, stream)?;
        if short {
            route.logits_fp32 = at(&s.route_logits, 0).as_typed_ptr::<f32>();
            ops_norm::moe_sigmoid_bias_topk_fp32(&route, stream)?;
            if shared.2 != As::Gated {
                self.gated(shape.shared_inner, rows, stream)?;
            }
        } else {
            self.mlp(sess, &layer.mlp, shape.shared_inner, rows, stream)?;
            let Dense::Plain(LinearWeight::Fp16 { weight, .. }) = &moe.router else {
                bail!("the router's weights are not FP16");
            };
            if rows >= ROUTER_ROWS {
                let desc = OnecatGemmFp16Desc {
                    a: x.as_ptr(),
                    b: weight.as_ptr(),
                    bias: ptr::null(),
                    c: s.route_logits.as_mut_ptr(),
                    m: rows,
                    n: shape.experts,
                    k: shape.hidden,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: true,
                    accumulate_fp32: true,
                };
                ops_linear::gemm_fp16(sess, &desc, stream)?;
                route.logits_fp32 = at(&s.route_logits, 0).as_typed_ptr::<f32>();
                ops_norm::moe_sigmoid_bias_topk_fp32(&route, stream)?;
            } else {
                route.gate_weight_fp16 = weight.as_ptr();
                route.logits_scratch = at_mut(&s.route_logits, 0).as_typed_mut_ptr::<f32>();
                ops_norm::moe_gate_sigmoid_bias_topk_fp16(&route, stream)?;
            }
            let into = at_mut(&s.expert_in, 0);
            moe.into.forward(sess, x, into, rows, &s.work, stream)?;
        }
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
        let back = (at(&s.expert_out, 0), &moe.out);
        let shared = (at(&s.inner, 0), &layer.mlp.down);
        let out = at_mut(&s.out, 0);
        if !(short && short::beside([back, shared], out, rows, stream)?) {
            let to = at_mut(&s.normed, 0);
            back.1.forward(sess, back.0, to, rows, &s.work, stream)?;
            if short {
                shared
                    .1
                    .forward(sess, shared.0, out, rows, &s.work, stream)?;
            }
            ops_norm::add_fp16(
                at(&s.out, 0),
                at(&s.normed, 0),
                out,
                i64::from(rows) * i64::from(shape.hidden),
                stream,
            )?;
        }
        self.write_streams(flow, layer.ffn_out_norm, rows, stream)
    }
}
