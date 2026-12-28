// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Norm: from one block to the next over four hyper-connection streams that are not mixed with each
// other. Norms the block's output, adds it to each stream with its weight, works out the next block's
// weights from the streams, collapses them with these and norms the result.
//
// Two launches. Every quantity that needs a whole row is a function of 32 sums over its columns: the
// output's size, the products of the streams with each other and with the output, and the weight rows
// times both. The first launch takes the sums by parts of the columns; the second adds the parts up
// and writes the streams and the next input in one pass.
// Zero Torch / Python / getenv. lmem == 0B.

#include "kernels/common/core_common.cuh"
#include "onecat/ops_norm_quant.h"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::check_kernel_launch;

constexpr int S = 4;         // Streams.
constexpr int kSums = 32;    // See the file's head.
constexpr int kRowsX = 0;    // [8] weight row times streams
constexpr int kRowsO = 8;    // [8] weight row times output, by the weights of the output
constexpr int kGram = 16;    // [10] stream times stream: 00 01 02 03 11 12 13 22 23 33
constexpr int kCross = 26;   // [4] stream times output
constexpr int kOutW = 30;    // output, scaled by the norm's weight, squared
constexpr int kOut = 31;     // output squared

__device__ __forceinline__ int gram_at(int s, int t) {  // s <= t
  return kGram + s * S - (s * (s - 1)) / 2 + (t - s);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Grid: [parts of the columns, rows]. Four threads take a column, one for each stream.
__global__ __launch_bounds__(256, 4) void hc_plain_sums_kernel(OnecatHcPlainStepDesc a) {
  __shared__ float s_sum[8][kSums];
  const int32_t row = static_cast<int32_t>(blockIdx.y), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const int32_t h = a.hidden_size, parts = static_cast<int32_t>(gridDim.x);
  const int32_t cols = h / parts, from = static_cast<int32_t>(blockIdx.x) * cols;
  const int32_t s = tid & 3;
  const float* x = a.streams_fp32 + static_cast<int64_t>(row) * S * h;
  const __half* out = static_cast<const __half*>(a.block_out_fp16);
  const __half* out_w = static_cast<const __half*>(a.out_norm_w_fp16);
  const __half* fn = static_cast<const __half*>(a.fn_weight_fp16);
  const float post = out != nullptr ? __ldg(a.prev_post_fp32 + static_cast<int64_t>(row) * S + s)
                                    : 0.0f;
  float v[kSums];
#pragma unroll
  for (int i = 0; i < kSums; ++i) v[i] = 0.0f;
  for (int32_t d = from + (tid >> 2); d < from + cols; d += 64) {
    float xs[S];
#pragma unroll
    for (int t = 0; t < S; ++t) xs[t] = x[static_cast<int64_t>(t) * h + d];
    const float mine = s == 0 ? xs[0] : s == 1 ? xs[1] : s == 2 ? xs[2] : xs[3];
    float o = 0.0f, ow = 0.0f;
    if (out != nullptr) {
      o = __half2float(__ldg(out + static_cast<int64_t>(row) * h + d));
      ow = o * __half2float(__ldg(out_w + d));
    }
    const float po = post * ow;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float w =
          __half2float(__ldg(fn + (static_cast<int64_t>(r) * S + s) * h + d));
      v[kRowsX + r] = fmaf(w, mine, v[kRowsX + r]);
      v[kRowsO + r] = fmaf(w, po, v[kRowsO + r]);
    }
    if (s == 0) {
      v[kGram + 0] = fmaf(xs[0], xs[0], v[kGram + 0]);
      v[kGram + 1] = fmaf(xs[0], xs[1], v[kGram + 1]);
      v[kGram + 2] = fmaf(xs[0], xs[2], v[kGram + 2]);
      v[kGram + 3] = fmaf(xs[0], xs[3], v[kGram + 3]);
      v[kCross + 0] = fmaf(xs[0], ow, v[kCross + 0]);
    } else if (s == 1) {
      v[kGram + 4] = fmaf(xs[1], xs[1], v[kGram + 4]);
      v[kGram + 5] = fmaf(xs[1], xs[2], v[kGram + 5]);
      v[kGram + 6] = fmaf(xs[1], xs[3], v[kGram + 6]);
      v[kCross + 1] = fmaf(xs[1], ow, v[kCross + 1]);
    } else if (s == 2) {
      v[kGram + 7] = fmaf(xs[2], xs[2], v[kGram + 7]);
      v[kGram + 8] = fmaf(xs[2], xs[3], v[kGram + 8]);
      v[kCross + 2] = fmaf(xs[2], ow, v[kCross + 2]);
    } else {
      v[kGram + 9] = fmaf(xs[3], xs[3], v[kGram + 9]);
      v[kCross + 3] = fmaf(xs[3], ow, v[kCross + 3]);
      v[kOutW] = fmaf(ow, ow, v[kOutW]);
      v[kOut] = fmaf(o, o, v[kOut]);
    }
  }
#pragma unroll
  for (int i = 0; i < kSums; ++i) {
    float t = v[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
    if (lane == i) s_sum[warp][i] = t;
  }
  __syncthreads();
  if (warp == 0) {
    float t = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) t += s_sum[w][lane];
    a.sums_fp32[(static_cast<int64_t>(row) * parts + blockIdx.x) * kSums + lane] = t;
  }
}

// Grid: [slices of the columns, rows].
__global__ __launch_bounds__(256, 4) void hc_plain_write_kernel(OnecatHcPlainStepDesc a,
                                                                int32_t parts) {
  __shared__ float s_sum[8][kSums];
  __shared__ float s_all[kSums];
  __shared__ float s_add[S], s_pre[S], s_inv;
  const int32_t row = static_cast<int32_t>(blockIdx.y), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31, h = a.hidden_size;
  const float* sums = a.sums_fp32 + static_cast<int64_t>(row) * parts * kSums;
  float t = 0.0f;
  for (int32_t p = warp; p < parts; p += 8) t += __ldg(sums + p * kSums + lane);
  s_sum[warp][lane] = t;
  __syncthreads();
  if (warp == 0) {
    t = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) t += s_sum[w][lane];
    s_all[lane] = t;
  }
  __syncthreads();
  if (tid == 0) {
    const float n = 1.0f / static_cast<float>(h);
    const float inv_o = rsqrtf(s_all[kOut] * n + a.norm_eps);
    float add[S], g[S][S], all = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
      add[s] = a.block_out_fp16 != nullptr
                   ? a.prev_post_fp32[static_cast<int64_t>(row) * S + s] * inv_o
                   : 0.0f;
    }
#pragma unroll
    for (int s = 0; s < S; ++s) {
#pragma unroll
      for (int u = s; u < S; ++u) {
        g[s][u] = s_all[gram_at(s, u)] + add[s] * s_all[kCross + u] + add[u] * s_all[kCross + s] +
                  add[s] * add[u] * s_all[kOutW];
      }
      all += g[s][s];
    }
    const float inv_all = rsqrtf(all * n * 0.25f + a.norm_eps);
    float pre[S], size = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
      const float p = (s_all[kRowsX + s] + inv_o * s_all[kRowsO + s]) * inv_all;
      const float q = (s_all[kRowsX + S + s] + inv_o * s_all[kRowsO + S + s]) * inv_all;
      pre[s] = sigmoid(p * a.scale_fp32[0] + a.base_fp32[s]) + a.hc_eps;
      if (blockIdx.x == 0) {
        a.out_post_fp32[static_cast<int64_t>(row) * S + s] =
            2.0f * sigmoid(q * a.scale_fp32[1] + a.base_fp32[S + s]) + a.hc_eps;
      }
      s_pre[s] = pre[s];
      s_add[s] = add[s];
    }
#pragma unroll
    for (int s = 0; s < S; ++s) {
      size += pre[s] * pre[s] * g[s][s];
#pragma unroll
      for (int u = s + 1; u < S; ++u) size += 2.0f * pre[s] * pre[u] * g[s][u];
    }
    s_inv = rsqrtf(fmaxf(size, 0.0f) * n + a.norm_eps);
  }
  __syncthreads();

  float* x = a.streams_fp32 + static_cast<int64_t>(row) * S * h;
  const __half* out = static_cast<const __half*>(a.block_out_fp16);
  const __half* out_w = static_cast<const __half*>(a.out_norm_w_fp16);
  const __half* in_w = static_cast<const __half*>(a.in_norm_w_fp16);
  __half* to = static_cast<__half*>(a.out_fp16) + static_cast<int64_t>(row) * h;
  const int32_t pairs = h / 2, slices = static_cast<int32_t>(gridDim.x);
  const int32_t first = static_cast<int32_t>(blockIdx.x) * (pairs / slices);
  for (int32_t d = first + tid; d < first + pairs / slices; d += 256) {
    float2 ow = make_float2(0.0f, 0.0f), c = ow;
    if (out != nullptr) {
      const float2 o = __half22float2(
          __ldg(reinterpret_cast<const half2*>(out + static_cast<int64_t>(row) * h) + d));
      const float2 w = __half22float2(__ldg(reinterpret_cast<const half2*>(out_w) + d));
      ow = make_float2(o.x * w.x, o.y * w.y);
    }
#pragma unroll
    for (int s = 0; s < S; ++s) {
      float2* at = reinterpret_cast<float2*>(x + static_cast<int64_t>(s) * h) + d;
      float2 v = *at;
      if (out != nullptr) {
        v = make_float2(fmaf(s_add[s], ow.x, v.x), fmaf(s_add[s], ow.y, v.y));
        *at = v;
      }
      c = make_float2(fmaf(s_pre[s], v.x, c.x), fmaf(s_pre[s], v.y, c.y));
    }
    const float2 w = __half22float2(__ldg(reinterpret_cast<const half2*>(in_w) + d));
    reinterpret_cast<half2*>(to)[d] = __floats2half2_rn(c.x * s_inv * w.x, c.y * s_inv * w.y);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_hc_plain_step_fp16(const OnecatHcPlainStepDesc* desc,
                                                  OnecatStream stream) {
  const char* what = "onecat_hc_plain_step_fp16";
  if (desc != nullptr && desc->num_tokens <= 0) return ONECAT_OK;
  if (desc == nullptr || !desc->streams_fp32 || !desc->fn_weight_fp16 || !desc->scale_fp32 ||
      !desc->base_fp32 || !desc->in_norm_w_fp16 || !desc->out_fp16 || !desc->out_post_fp32 ||
      !desc->sums_fp32 || desc->hidden_size <= 0 || desc->hidden_size % 1536 != 0 ||
      (desc->block_out_fp16 != nullptr &&
       (!desc->out_norm_w_fp16 || !desc->prev_post_fp32 ||
        desc->prev_post_fp32 == desc->out_post_fp32))) {
    onecat::detail::set_last_error("%s: invalid args", what);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const auto rows = static_cast<unsigned int>(desc->num_tokens);
  // Few rows are cut finer, so that they use the whole device.
  const int32_t parts = rows <= 1 ? 48 : rows <= 4 ? 24 : 12;
  hc_plain_sums_kernel<<<dim3(static_cast<unsigned int>(parts), rows), 256, 0, cs>>>(*desc);
  hc_plain_write_kernel<<<dim3(rows <= 8 ? 6u : 3u, rows), 256, 0, cs>>>(*desc, parts);
  return check_kernel_launch(what);
}
