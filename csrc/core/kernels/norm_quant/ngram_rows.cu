// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Norm: n-gram table rows in BF16, and their gate into the streams of a hyper-connection with an
// offset for every stream and channel. Zero Torch / Python / getenv. lmem == 0B.

#include "kernels/common/core_common.cuh"
#include "onecat/ops_norm_quant.h"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_sum;

constexpr float kEps = 1.1920929e-07f;  // 2^-23

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

// A warp takes one row of `dim` numbers. Grid: [groups of eight heads, tokens].
__global__ __launch_bounds__(256, 4) void ngram_norm_rows_kernel(
    const uint16_t* __restrict__ rows, const float* __restrict__ head_w,
    const int32_t* __restrict__ valid, __half* __restrict__ out, int32_t heads, int32_t dim) {
  const int32_t tok = static_cast<int32_t>(blockIdx.y), lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t h = static_cast<int32_t>(blockIdx.x) * 8 + static_cast<int32_t>(threadIdx.x >> 5);
  if (h >= heads) return;
  const int64_t at = (static_cast<int64_t>(tok) * heads + h) * dim;
  const bool counts = __ldg(valid + tok) != 0;
  float sq = 0.0f;
  for (int32_t d = lane; d < dim; d += 32) {
    const float x = bf16_to_f32(__ldg(rows + at + d));
    sq = fmaf(x, x, sq);
  }
  const float inv = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(dim) + kEps);
  for (int32_t d = lane; d < dim; d += 32) {
    const float x = bf16_to_f32(__ldg(rows + at + d)) * inv *
                    __ldg(head_w + static_cast<int64_t>(h) * dim + d);
    out[at + d] = __float2half_rn(counts ? x : 0.0f);
  }
}

// Grid: [streams, tokens].
__global__ __launch_bounds__(256, 4) void ngram_gate_offsets_kernel(OnecatNgramGateOffsetsDesc a) {
  __shared__ float s_sum[8];
  const int32_t tok = static_cast<int32_t>(blockIdx.y), st = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x), h = a.hidden;
  if (__ldg(a.valid + tok) == 0) return;
  const __half* kv = static_cast<const __half*>(a.kv_fp16) +
                     static_cast<int64_t>(tok) * (a.streams + 1) * h;
  const __half* key = kv + static_cast<int64_t>(st) * h;
  const __half* value = kv + static_cast<int64_t>(a.streams) * h;
  const float* key_b = a.kv_bias_fp32 + static_cast<int64_t>(st) * h;
  const float* value_b = a.kv_bias_fp32 + static_cast<int64_t>(a.streams) * h;
  const float* gate_w = a.gate_w_fp32 + static_cast<int64_t>(st) * h;
  const float* offsets = a.offsets_fp32 + static_cast<int64_t>(st) * h;
  float* x = a.hidden_inout_fp32 + (static_cast<int64_t>(tok) * a.streams + st) * h;

  float dot = 0.0f, xx = 0.0f, kk = 0.0f, vv = 0.0f;
  for (int32_t d = tid; d < h; d += 256) {
    const float q = x[d], k = __half2float(__ldg(key + d)) + __ldg(key_b + d);
    const float v = __half2float(__ldg(value + d)) + __ldg(value_b + d);
    dot = fmaf(q * __ldg(gate_w + d), k, dot);
    xx = fmaf(q, q, xx);
    kk = fmaf(k, k, kk);
    vv = fmaf(v, v, vv);
  }
  const float n = 1.0f / static_cast<float>(h);
  dot = block_reduce_sum<8>(dot, s_sum);
  const float rx = rsqrtf(block_reduce_sum<8>(xx, s_sum) * n + kEps);
  const float rk = rsqrtf(block_reduce_sum<8>(kk, s_sum) * n + kEps);
  const float rv = rsqrtf(block_reduce_sum<8>(vv, s_sum) * n + kEps);
  const float d0 = dot * rx * rk * rsqrtf(static_cast<float>(h));
  const float gate = 1.0f / (1.0f + expf(-copysignf(sqrtf(fmaxf(fabsf(d0), 1e-6f)), d0)));
  for (int32_t d = tid; d < h; d += 256) {
    const float v = (__half2float(__ldg(value + d)) + __ldg(value_b + d)) * rv *
                    __ldg(a.value_w_fp32 + d);
    x[d] = fmaf(v, gate + __ldg(offsets + d), x[d]);
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_ngram_embed_norm_rows_bf16(const uint16_t* rows_bf16, const float* head_w_fp32,
                                               const int32_t* valid, void* out_fp16,
                                               int32_t num_tokens, int32_t heads, int32_t dim,
                                               OnecatStream stream) {
  const char* what = "onecat_ngram_embed_norm_rows_bf16";
  if (num_tokens <= 0) return ONECAT_OK;
  if (!rows_bf16 || !head_w_fp32 || !valid || !out_fp16 || heads <= 0 || dim <= 0) {
    onecat::detail::set_last_error("%s: invalid args", what);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const dim3 grid(static_cast<unsigned int>((heads + 7) / 8), static_cast<unsigned int>(num_tokens));
  ngram_norm_rows_kernel<<<grid, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
      rows_bf16, head_w_fp32, valid, static_cast<__half*>(out_fp16), heads, dim);
  return check_kernel_launch(what);
}

OnecatStatus onecat_ngram_embed_gate_offsets_fp32(const OnecatNgramGateOffsetsDesc* desc,
                                                  OnecatStream stream) {
  const char* what = "onecat_ngram_embed_gate_offsets_fp32";
  if (desc != nullptr && desc->num_tokens <= 0) return ONECAT_OK;
  if (desc == nullptr || !desc->kv_fp16 || !desc->kv_bias_fp32 || !desc->gate_w_fp32 ||
      !desc->value_w_fp32 || !desc->offsets_fp32 || !desc->valid || !desc->hidden_inout_fp32 ||
      desc->streams <= 0 || desc->hidden <= 0) {
    onecat::detail::set_last_error("%s: invalid args", what);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const dim3 grid(static_cast<unsigned int>(desc->streams),
                  static_cast<unsigned int>(desc->num_tokens));
  ngram_gate_offsets_kernel<<<grid, 256, 0, onecat::detail::unwrap_stream(stream)>>>(*desc);
  return check_kernel_launch(what);
}

}  // extern "C"
