// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — L2 Core Attention: 576-Dim Absorbed MLA Prep (Interleaved
// RoPE on Q_rope & K_rope, RMSNorm on c_kv[512], DCP Per-64-Group INT8 c_kv +
// FP16 k_rope Paged Write, and 576-Dim FP16 SWA Window Ring Write / Commit).
// Portable across SM70 & SM86. Zero Torch / Python / getenv. lmem == 0B.

#include "kernels/attention/mla_latent576_keep.cuh"
#include "kernels/common/core_common.cuh"
#include "onecat/ops_attention_mla.h"

#include <cmath>
#include <cstdint>

namespace {

using onecat::mla576_keep::Keep;
using onecat::mla576_keep::keep_row;
using onecat::sm70::check_kernel_launch;

__host__ __device__ __forceinline__ int32_t m576_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) ++s;
  return s;
}

__global__ __launch_bounds__(256, 4) void mla_latent576_prep_fp16_kernel(
    const __half* __restrict__ q_rope_in, __half* __restrict__ q_rope_out,
    const Keep keep, int32_t num_tokens, int32_t num_q_heads, int32_t q_in_stride,
    int32_t q_in_offset, int32_t q_out_stride, int32_t q_out_offset, int32_t q_in_halves) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t y_blk = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t rp = min(max(__ldg(keep.rope_rows + tok), 0), keep.max_position - 1);
  const float* cs = keep.cos_sin_cache + static_cast<int64_t>(rp) * 64;

  // Q rope blocks (8 warps = 8 heads per CTA, interleaved -> half-split [0..32, 32..64]).
  if (y_blk > 0) {
    const int32_t h = (y_blk - 1) * 8 + warp;
    if (h >= num_q_heads) return;
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    const __half* qin =
        q_rope_in +
        (static_cast<int64_t>(tok) * num_q_heads + h) * q_in_stride +
        q_in_offset;
    __half* qout =
        q_rope_out +
        (static_cast<int64_t>(tok) * num_q_heads + h) * q_out_stride +
        q_out_offset;
    const float a = __half2float(q_in_halves ? qin[lane] : __ldg(qin + lane * 2));
    const float b = __half2float(q_in_halves ? qin[32 + lane] : __ldg(qin + lane * 2 + 1));
    qout[lane] = __float2half_rn(a * c - b * s);
    qout[32 + lane] = __float2half_rn(b * c + a * s);
    return;
  }

  // The row's own part (y_blk == 0).
  __shared__ alignas(16) __half s_kv[576];
  __shared__ float s_red[8];
  keep_row(keep, tok, s_kv, s_red);
}

__global__ __launch_bounds__(256, 4) void mla_ring576_commit_fp16_kernel(
    const __half* __restrict__ kv_normed_fp16,
    __half* __restrict__ win_ring_fp16,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions, int32_t num_seqs,
    int32_t window_size, int32_t win_ring_len) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int32_t slot = __ldg(state_slots + seq);
  if (slot < 0) return;
  const int32_t q_start = __ldg(query_start_loc + seq);
  const int32_t q_end = __ldg(query_start_loc + seq + 1);
  if (q_end <= q_start) return;
  const int32_t commit_start = max(q_start, q_end - window_size);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __half* slot_ring =
      win_ring_fp16 + static_cast<int64_t>(slot) * win_ring_len * 576;
  for (int32_t tok = commit_start; tok < q_end; ++tok) {
    const int32_t pos = __ldg(positions + tok);
    if (pos >= 0 && tid < 72) {
      const uint4 v = __ldg(
          reinterpret_cast<const uint4*>(
              kv_normed_fp16 + static_cast<int64_t>(tok) * 576) +
          tid);
      reinterpret_cast<uint4*>(
          slot_ring + static_cast<int64_t>(pos % win_ring_len) * 576)[tid] = v;
    }
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_mla_latent576_prep_fp16(
    const OnecatMlaLatent576PrepDesc* desc, OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_latent576_prep_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  const bool has_q =
      (desc->q_rope_in_fp16 != nullptr && desc->q_rope_out_fp16 != nullptr &&
       desc->num_q_heads > 0);
  if (!desc->kv_a_raw_fp16 || !desc->kv_norm_w_fp16 || !desc->cos_sin_cache ||
      !desc->positions || desc->max_position <= 0 ||
      (dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size ||
      (desc->write_paged != 0 &&
       (!desc->c_kv_cache_i8 || !desc->c_kv_scales_fp32 ||
        !desc->k_rope_cache_fp16 || !desc->block_table || !desc->token_to_seq ||
        desc->max_blocks_per_seq <= 0 || desc->block_size <= 0)) ||
      (desc->direct_ring_write != 0 &&
       (!desc->win_ring_fp16 || !desc->token_to_seq || !desc->state_slots ||
        desc->win_ring_len <= 0))) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_latent576_prep_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_latent576_prep_fp16");
  }
  const int32_t q_blks = has_q ? ((desc->num_q_heads + 7) / 8) : 0;
  const dim3 grid(static_cast<unsigned int>(desc->num_tokens),
                  static_cast<unsigned int>(1 + q_blks));
  const Keep keep{static_cast<const __half*>(desc->kv_a_raw_fp16),
                  static_cast<const __half*>(desc->kv_norm_w_fp16),
                  static_cast<__half*>(desc->kv_normed_out_fp16),
                  static_cast<__half*>(desc->win_ring_fp16),
                  static_cast<int8_t*>(desc->c_kv_cache_i8),
                  desc->c_kv_scales_fp32,
                  static_cast<__half*>(desc->k_rope_cache_fp16),
                  desc->cos_sin_cache,
                  desc->block_table,
                  desc->token_to_seq,
                  desc->state_slots,
                  desc->positions,
                  desc->rope_rows != nullptr ? desc->rope_rows : desc->positions,
                  desc->max_position,
                  desc->max_blocks_per_seq,
                  desc->block_size,
                  desc->win_ring_len,
                  dcp_size - 1,
                  m576_pow2_shift(dcp_size),
                  desc->dcp_rank,
                  desc->virtual_dummy_block,
                  desc->phys_dummy_block,
                  desc->write_paged,
                  desc->direct_ring_write,
                  desc->norm_eps};
  mla_latent576_prep_fp16_kernel<<<grid, 256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->q_rope_in_fp16),
      static_cast<__half*>(desc->q_rope_out_fp16), keep, desc->num_tokens,
      desc->num_q_heads, desc->q_in_stride, desc->q_in_offset,
      desc->q_out_stride, desc->q_out_offset, desc->q_in_halves);
  return check_kernel_launch("onecat_attn_mla_latent576_prep_fp16");
}

OnecatStatus onecat_attn_mla_ring576_commit_fp16(
    const OnecatMlaRingCommitDesc* desc, OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_ring576_commit_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs <= 0) return ONECAT_OK;
  if (!desc->kv_normed_fp16 || !desc->win_ring_fp16 || !desc->query_start_loc ||
      !desc->state_slots || !desc->positions || desc->window_size <= 0 ||
      desc->win_ring_len <= 0) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_ring576_commit_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_ring576_commit_fp16");
  }
  mla_ring576_commit_fp16_kernel<<<static_cast<unsigned int>(desc->num_seqs),
                                   256, 0,
                                   onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->kv_normed_fp16),
      static_cast<__half*>(desc->win_ring_fp16), desc->query_start_loc,
      desc->state_slots, desc->positions, desc->num_seqs, desc->window_size,
      desc->win_ring_len);
  return check_kernel_launch("onecat_attn_mla_ring576_commit_fp16");
}

}  // extern "C"
