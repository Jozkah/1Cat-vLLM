// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for Sinkhorn hyper-connections (mHC) and N-gram embedding ops.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatHcCollapseExpandDesc, OnecatHcMixesDesc, OnecatHcPlainStepDesc, OnecatHcTransitionDesc,
    OnecatNgramGateDesc, OnecatNgramGateOffsetsDesc, OnecatStream,
};
use onecat_sys::{Comm, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn hc_init_fp32(
    embed_fp16: DevicePtr,
    hidden_fp32: DeviceMutPtr,
    pre_fp32: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_init_fp32(
            embed_fp16.as_ptr(),
            hidden_fp32.as_typed_mut_ptr::<f32>(),
            pre_fp32.as_typed_mut_ptr::<f32>(),
            num_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn hc_mixes_fp32(desc: &OnecatHcMixesDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_mixes_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_collapse_norm_fp16(
    desc: &OnecatHcCollapseExpandDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hc_collapse_norm_fp16(desc, stream) })?;
    Ok(())
}

/// The mixes of the streams of `mixes` and the collapse of the block in one call: `out_fp16` (FP16
/// `[T, hidden]`) is the RMS-normalised, `norm_w_fp16`-scaled sum of the streams weighted by the
/// pre mixes, which land in `mixes.out_pre_fp32` next to the post and comb mixes. Same results as
/// `hc_mixes_fp32` followed by `hc_collapse_norm_fp16` with `eps = mixes.norm_eps`.
#[inline]
pub fn hc_mixes_collapse_norm_fp16(
    mixes: &OnecatHcMixesDesc,
    norm_w_fp16: DevicePtr,
    out_fp16: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_mixes_collapse_norm_fp16(
            mixes,
            norm_w_fp16.as_ptr(),
            out_fp16.as_mut_ptr(),
            stream,
        )
    })?;
    Ok(())
}

/// From one block to the next over streams that are not mixed with each other.
#[inline]
pub fn hc_plain_step_fp16(desc: &OnecatHcPlainStepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_plain_step_fp16(desc, stream) })?;
    Ok(())
}

/// The same with the block's output in parts, one on each rank: their sum is written in its place. `false`,
/// with nothing done, where the ranks cannot meet inside of the step.
#[inline]
pub fn hc_plain_meet_step_fp16(
    comm: &Comm,
    desc: &OnecatHcPlainStepDesc,
    stream: OnecatStream,
) -> Result<bool> {
    let status = unsafe { ffi::onecat_hc_plain_meet_step_fp16(comm.raw(), desc, stream) };
    if status == ffi::OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(status)?;
    Ok(true)
}

#[inline]
pub fn hc_expand_fp32(desc: &OnecatHcCollapseExpandDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_expand_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_expand_and_mixes_fp32(desc: &OnecatHcTransitionDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_expand_and_mixes_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_mixes_split80_fp32(desc: &OnecatHcMixesDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_mixes_split80_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_transition_fp32(desc: &OnecatHcTransitionDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_transition_fp32(desc, stream) })?;
    Ok(())
}

/// Fused scaled-FP16 4-stream unpack -> FP32 `hidden_inout_fp32` + next-block mHC mixes +
/// delayed-pre collapse RMSNorm -> `collapse_out_fp16` in one pass.
#[inline]
pub fn hc_unpack_mixes_collapse_norm_fp16(
    src_fp16: DevicePtr,
    src_scales: DevicePtr,
    desc: &OnecatHcTransitionDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_unpack_mixes_collapse_norm_fp16(
            src_fp16.as_ptr(),
            src_scales.as_typed_ptr::<f32>(),
            desc,
            stream,
        )
    })?;
    Ok(())
}

/// Fused 4-stream FP32 mHC expand + per-row absmax scaled FP16 pack directly into `dst_fp16` and
/// `dst_scales` without writing back `hidden_fp32`.
#[inline]
pub fn hc_expand_pack_fp16_scaled(
    desc: &OnecatHcCollapseExpandDesc,
    dst_fp16: DeviceMutPtr,
    dst_scales: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_expand_pack_fp16_scaled(
            desc,
            dst_fp16.as_mut_ptr(),
            dst_scales.as_typed_mut_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn comm_ll_ar_mhc_transition_fp32(
    comm: &Comm,
    desc: &OnecatHcTransitionDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_ll_ar_mhc_transition_fp32(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn comm_ll_ar_mhc_w2_sg4_transition_fp32(
    comm: &Comm,
    desc: &OnecatHcTransitionDesc,
    prev_w2_sg4_fp32: DevicePtr,
    prev_shared_fp16: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_ll_ar_mhc_w2_sg4_transition_fp32(
            comm.raw(),
            desc,
            prev_w2_sg4_fp32.as_typed_ptr::<f32>(),
            prev_shared_fp16.as_ptr(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn ngram_embed_decode_rows_fp16(
    raw_rows: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_rows: i32,
    row_bias: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_ngram_embed_decode_rows_fp16(
            raw_rows.as_typed_ptr::<u8>(),
            out_fp16.as_mut_ptr(),
            num_rows,
            row_bias,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn ngram_embed_gate_fp32(desc: &OnecatNgramGateDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_ngram_embed_gate_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tensor_add_fp32_fp16(
    a_fp32: DevicePtr,
    b_fp16: DevicePtr,
    out_fp32: DeviceMutPtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_tensor_add_fp32_fp16(
            a_fp32.as_typed_ptr::<f32>(),
            b_fp16.as_ptr(),
            out_fp32.as_typed_mut_ptr::<f32>(),
            numel,
            stream,
        )
    })?;
    Ok(())
}

/// Rows `(heads, dim)` a token in BF16, each divided by its RMS and scaled by its head's weights.
pub fn ngram_embed_norm_rows_bf16(
    rows_bf16: DevicePtr,
    head_w_fp32: DevicePtr,
    valid: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_tokens: i32,
    (heads, dim): (i32, i32),
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_ngram_embed_norm_rows_bf16(
            rows_bf16.as_typed_ptr::<u16>(),
            head_w_fp32.as_typed_ptr::<f32>(),
            valid.as_typed_ptr::<i32>(),
            out_fp16.as_mut_ptr(),
            num_tokens,
            heads,
            dim,
            stream,
        )
    })?;
    Ok(())
}

/// Adds each token's n-gram value to its streams, through a gate with offsets by stream and channel.
pub fn ngram_embed_gate_offsets_fp32(
    desc: &OnecatNgramGateOffsetsDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_ngram_embed_gate_offsets_fp32(desc, stream) })?;
    Ok(())
}
