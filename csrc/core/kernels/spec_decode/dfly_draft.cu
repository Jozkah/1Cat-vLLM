// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Spec: what a DFly block drafter needs beside the products and the attention. It drafts a block of
// tokens at once from the last token and the target's hidden state, then goes through the block's
// positions and corrects the logits of each one by the token picked just before it.
// Zero Torch / Python / getenv. lmem == 0B.

#include "kernels/common/core_common.cuh"
#include "onecat/ops_spec_decode.h"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::check_kernel_launch;

constexpr int32_t kMostInner = 3072, kMostRank = 256;

// Adds the gated fusion to the first rows of every sequence.
__global__ __launch_bounds__(256) void dfly_block_kernel(OnecatDflyBlockDesc d) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t h = d.hidden_size;
  if (i >= static_cast<int64_t>(d.num_seqs) * d.width * h) return;
  const int64_t row = i / h, col = i - row * h, seq = row / d.width;
  const int32_t j = static_cast<int32_t>(row - seq * d.width);
  float v = __half2float(static_cast<const __half*>(d.emb_fp16)[i]);
  if (j < d.fused_slots) {
    v += __half2float(static_cast<const __half*>(d.fused_fp16)[seq * h + col]) *
         d.gates_fp32[j * h + col];
  }
  static_cast<__half*>(d.out_fp16)[i] = __float2half(v);
}

// Grid: [side of the pair, sequence].
__global__ __launch_bounds__(256, 4) void dfly_pair_kernel(OnecatDflyPairDesc d) {
  __shared__ float s_sum[8];
  const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int32_t h = d.hidden_size, seq = static_cast<int32_t>(blockIdx.y);
  const bool left = blockIdx.x == 0;
  const __half* x = static_cast<const __half*>(left ? d.a_fp16 : d.b_fp16) +
                    static_cast<int64_t>(seq) * (left ? d.a_row_stride : 1) * h;
  const __half* w = static_cast<const __half*>(left ? d.a_norm_fp16 : d.b_norm_fp16);
  __half* out = static_cast<__half*>(d.out_fp16) + (2LL * seq + (left ? 0 : 1)) * h;
  float sum = 0.0f;
  for (int32_t i = tid; i < h; i += 256) {
    const float v = __half2float(x[i]);
    sum = fmaf(v, v, sum);
  }
#pragma unroll
  for (int k = 16; k > 0; k >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, k);
  if (lane == 0) s_sum[warp] = sum;
  __syncthreads();
  sum = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) sum += s_sum[k];
  const float inv = rsqrtf(sum / static_cast<float>(h) + d.eps);
  for (int32_t i = tid; i < h; i += 256) {
    out[i] = __float2half(__half2float(x[i]) * inv * __half2float(w[i]));
  }
}

// silu(gate) * up, times `down`. Grid: [groups of 8 rows of `down`, sequence]: a warp multiplies one row,
// whose columns it reads side by side.
constexpr int32_t kRowsPerBlock = 8;
__global__ __launch_bounds__(kRowsPerBlock * 32, 4) void dfly_delta_kernel(OnecatDflyDeltaDesc d) {
  __shared__ __align__(8) float s_inner[kMostInner];
  const int32_t tid = static_cast<int32_t>(threadIdx.x), lane = tid & 31;
  const int32_t seq = static_cast<int32_t>(blockIdx.y);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * kRowsPerBlock + (tid >> 5);
  const __half* gate = static_cast<const __half*>(d.gate_up_fp16) + 2LL * seq * d.inner_size;
  const __half* up = gate + d.inner_size;
  const __half* gate2 = nullptr;
  const __half* up2 = nullptr;
  if (d.plus_fp16 != nullptr) {
    gate2 = static_cast<const __half*>(d.plus_fp16) + 2LL * seq * d.plus_stride * d.inner_size;
    up2 = gate2 + d.inner_size;
  }
  for (int32_t i = tid; i < d.inner_size; i += kRowsPerBlock * 32) {
    float g = __half2float(gate[i]), u = __half2float(up[i]);
    if (gate2 != nullptr) {
      g += __half2float(gate2[i]);
      u += __half2float(up2[i]);
    }
    s_inner[i] = g / (1.0f + expf(-g)) * u;
  }
  __syncthreads();
  if (row >= d.rank_dim) return;
  const __half* w = static_cast<const __half*>(d.down_fp16) + static_cast<int64_t>(row) * d.down_stride;
  float sum = 0.0f;
  for (int32_t i = 2 * lane; i < d.inner_size; i += 64) {
    const float2 two = __half22float2(*reinterpret_cast<const half2*>(w + i));
    const float2 x = *reinterpret_cast<const float2*>(s_inner + i);
    sum = fmaf(two.x, x.x, fmaf(two.y, x.y, sum));
  }
#pragma unroll
  for (int k = 16; k > 0; k >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, k);
  if (lane == 0) {
    static_cast<__half*>(d.out_fp16)[static_cast<int64_t>(seq) * d.rank_dim + row] =
        __float2half(sum * d.scale);
  }
}

// Grid: [positions, sequence].
__global__ __launch_bounds__(256, 4) void dfly_confidence_kernel(
    const __half* hidden, const __half* delta, const __half* weight, float bias, float* out,
    int32_t num_seqs, int32_t row_stride, int32_t h, int32_t rank) {
  __shared__ float s_sum[8];
  const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int32_t j = static_cast<int32_t>(blockIdx.x), seq = static_cast<int32_t>(blockIdx.y);
  const __half* x = hidden + (static_cast<int64_t>(seq) * row_stride + j) * h;
  const __half* d = delta + (static_cast<int64_t>(j) * num_seqs + seq) * rank;
  float sum = 0.0f;
  for (int32_t i = tid; i < h; i += 256) {
    sum = fmaf(__half2float(x[i]), __half2float(weight[i]), sum);
  }
  for (int32_t i = tid; i < rank; i += 256) {
    sum = fmaf(__half2float(d[i]), __half2float(weight[h + i]), sum);
  }
#pragma unroll
  for (int k = 16; k > 0; k >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, k);
  if (lane == 0) s_sum[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    sum = bias;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += s_sum[k];
    out[static_cast<int64_t>(j) * num_seqs + seq] = 1.0f / (1.0f + expf(-sum));
  }
}

OnecatStatus refuse(const char* what) {
  onecat::detail::set_last_error("%s: invalid args", what);
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace

extern "C" {

OnecatStatus onecat_dfly_block_fp16(const OnecatDflyBlockDesc* desc, OnecatStream stream) {
  const char* what = "onecat_dfly_block_fp16";
  if (!desc || !desc->emb_fp16 || !desc->fused_fp16 ||
      !desc->gates_fp32 || !desc->out_fp16 || desc->num_seqs < 0 || desc->width <= 0 ||
      desc->fused_slots < 0 || desc->hidden_size <= 0) {
    return refuse(what);
  }
  if (desc->num_seqs == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const int64_t n = static_cast<int64_t>(desc->num_seqs) * desc->width * desc->hidden_size;
  dfly_block_kernel<<<static_cast<unsigned int>((n + 255) / 256), 256, 0,
                      onecat::detail::unwrap_stream(stream)>>>(*desc);
  return check_kernel_launch(what);
}

OnecatStatus onecat_dfly_pair_fp16(const OnecatDflyPairDesc* desc, OnecatStream stream) {
  const char* what = "onecat_dfly_pair_fp16";
  if (!desc || !desc->a_fp16 || !desc->a_norm_fp16 || !desc->b_fp16 || !desc->b_norm_fp16 ||
      !desc->out_fp16 || desc->num_seqs < 0 || desc->a_row_stride <= 0 || desc->hidden_size <= 0) {
    return refuse(what);
  }
  if (desc->num_seqs == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  dfly_pair_kernel<<<dim3(2, static_cast<unsigned int>(desc->num_seqs)), 256, 0,
                     onecat::detail::unwrap_stream(stream)>>>(*desc);
  return check_kernel_launch(what);
}

OnecatStatus onecat_dfly_delta_fp16(const OnecatDflyDeltaDesc* desc, OnecatStream stream) {
  const char* what = "onecat_dfly_delta_fp16";
  if (!desc || !desc->gate_up_fp16 || !desc->down_fp16 || !desc->out_fp16 || desc->num_seqs < 0 ||
      desc->inner_size <= 0 || desc->inner_size > kMostInner || desc->inner_size % 2 != 0 || desc->rank_dim <= 0 ||
      desc->rank_dim > kMostRank || desc->down_stride < desc->inner_size) {
    return refuse(what);
  }
  if (desc->num_seqs == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const dim3 grid((desc->rank_dim + kRowsPerBlock - 1) / kRowsPerBlock, desc->num_seqs);
  dfly_delta_kernel<<<grid, kRowsPerBlock * 32, 0, onecat::detail::unwrap_stream(stream)>>>(*desc);
  return check_kernel_launch(what);
}

OnecatStatus onecat_dfly_confidence_fp16(const void* hidden_fp16, const void* delta_fp16,
                                         const void* weight_fp16, float bias, float* out_fp32,
                                         int32_t num_seqs, int32_t positions, int32_t row_stride,
                                         int32_t hidden_size, int32_t rank_dim,
                                         OnecatStream stream) {
  const char* what = "onecat_dfly_confidence_fp16";
  if (!hidden_fp16 || !delta_fp16 || !weight_fp16 || !out_fp32 || num_seqs < 0 || positions < 0 ||
      row_stride < positions || hidden_size <= 0 || rank_dim <= 0) {
    return refuse(what);
  }
  if (num_seqs == 0 || positions == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  dfly_confidence_kernel<<<dim3(positions, num_seqs), 256, 0,
                           onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(hidden_fp16), static_cast<const __half*>(delta_fp16),
      static_cast<const __half*>(weight_fp16), bias, out_fp32, num_seqs, row_stride, hidden_size,
      rank_dim);
  return check_kernel_launch(what);
}

}  // extern "C"
