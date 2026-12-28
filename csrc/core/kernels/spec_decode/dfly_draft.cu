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

// Row j of a sequence: its token's embedding (j = 0) or the mask's, plus the gated fusion in the first rows.
__global__ __launch_bounds__(256) void dfly_block_kernel(OnecatDflyBlockDesc d) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t h = d.hidden_size;
  if (i >= static_cast<int64_t>(d.num_seqs) * d.width * h) return;
  const int64_t row = i / h, col = i - row * h, seq = row / d.width;
  const int32_t j = static_cast<int32_t>(row - seq * d.width);
  const __half* token = static_cast<const __half*>(d.token_emb_fp16);
  float v = __half2float(j == 0 ? token[seq * h + col]
                                : static_cast<const __half*>(d.mask_emb_fp16)[col]);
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

// silu(gate) * up, times `down`. One block a sequence: 256 / rank threads share a row of `down`.
__global__ __launch_bounds__(256, 2) void dfly_delta_kernel(OnecatDflyDeltaDesc d) {
  __shared__ float s_inner[kMostInner], s_part[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x), seq = static_cast<int32_t>(blockIdx.x);
  const __half* gate = static_cast<const __half*>(d.gate_up_fp16) + 2LL * seq * d.inner_size;
  const __half* up = gate + d.inner_size;
  for (int32_t i = tid; i < d.inner_size; i += 256) {
    const float g = __half2float(gate[i]);
    s_inner[i] = g / (1.0f + expf(-g)) * __half2float(up[i]);
  }
  __syncthreads();
  const int32_t parts = 256 / d.rank_dim, row = tid / parts, part = tid - row * parts;
  float sum = 0.0f;
  if (row < d.rank_dim) {
    const __half* w = static_cast<const __half*>(d.down_fp16) + static_cast<int64_t>(row) * d.down_stride;
    for (int32_t i = part; i < d.inner_size; i += parts) sum = fmaf(__half2float(w[i]), s_inner[i], sum);
  }
  s_part[tid] = sum;
  __syncthreads();
  if (part == 0 && row < d.rank_dim) {
    for (int32_t i = 1; i < parts; ++i) sum += s_part[tid + i];
    static_cast<__half*>(d.out_fp16)[static_cast<int64_t>(seq) * d.rank_dim + row] =
        __float2half(sum * d.scale);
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
  if (!desc || !desc->token_emb_fp16 || !desc->mask_emb_fp16 || !desc->fused_fp16 ||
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
      desc->inner_size <= 0 || desc->inner_size > kMostInner || desc->rank_dim <= 0 ||
      desc->rank_dim > kMostRank || desc->down_stride < desc->inner_size) {
    return refuse(what);
  }
  if (desc->num_seqs == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  dfly_delta_kernel<<<static_cast<unsigned int>(desc->num_seqs), 256, 0,
                      onecat::detail::unwrap_stream(stream)>>>(*desc);
  return check_kernel_launch(what);
}

}  // extern "C"
