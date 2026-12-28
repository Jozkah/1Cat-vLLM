// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Norm: from one block to the next over four hyper-connection streams that are not mixed with each
// other. Norms the block's output, adds it to each stream with its weight, works out the next block's
// weights from the streams, collapses them with these and norms the result.
//
// Every quantity that needs a whole row is a function of 32 sums over its columns: the output's size,
// the products of the streams with each other and with the output, and the weight rows times both. In
// a short pass one block a row takes the sums and then writes the streams and the next input. A long
// pass has more rows than the device has room for blocks of that size: there a first launch takes the
// sums by parts of the columns, and a second one adds the parts up and writes.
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

// The sums over the columns [from, to) of a row, as far as this thread takes them. A warp takes one
// stream and a lane two columns beside each other, so that a load reads whole lines; four warps share
// their 64 columns, and all of a block's take 16 columns for each of their warps at a time.
__device__ __forceinline__ void add_columns(const OnecatHcPlainStepDesc& a, int32_t row, int32_t from,
                                            int32_t to, int32_t warps, float (&v)[kSums]) {
  const int32_t h = a.hidden_size, tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31, s = warp & 3;
  const float* x = a.streams_fp32 + static_cast<int64_t>(row) * S * h;
  const __half* out = static_cast<const __half*>(a.block_out_fp16);
  const __half* out_w = static_cast<const __half*>(a.out_norm_w_fp16);
  const __half* fn = static_cast<const __half*>(a.fn_weight_fp16) + static_cast<int64_t>(s) * h;
  const float post = out != nullptr ? __ldg(a.prev_post_fp32 + static_cast<int64_t>(row) * S + s)
                                    : 0.0f;
  const auto two = [](const __half* at) {
    return __half22float2(__ldg(reinterpret_cast<const half2*>(at)));
  };
  const auto add = [](float& sum, float2 p, float2 q) {
    sum = fmaf(p.x, q.x, fmaf(p.y, q.y, sum));
  };
#pragma unroll
  for (int i = 0; i < kSums; ++i) v[i] = 0.0f;
  for (int32_t d = from + 64 * (warp >> 2) + 2 * lane; d < to; d += 16 * warps) {
    float2 xs[S];
#pragma unroll
    for (int t = 0; t < S; ++t) {
      xs[t] = *reinterpret_cast<const float2*>(x + static_cast<int64_t>(t) * h + d);
    }
    const float2 mine = s == 0 ? xs[0] : s == 1 ? xs[1] : s == 2 ? xs[2] : xs[3];
    float2 o = make_float2(0.0f, 0.0f), ow = o;
    if (out != nullptr) {
      const float2 w = two(out_w + d);
      o = two(out + static_cast<int64_t>(row) * h + d);
      ow = make_float2(o.x * w.x, o.y * w.y);
    }
    const float2 po = make_float2(post * ow.x, post * ow.y);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float2 w = two(fn + static_cast<int64_t>(r) * S * h + d);
      add(v[kRowsX + r], w, mine);
      add(v[kRowsO + r], w, po);
    }
    if (s == 0) {
      add(v[kGram + 0], xs[0], xs[0]);
      add(v[kGram + 1], xs[0], xs[1]);
      add(v[kGram + 2], xs[0], xs[2]);
      add(v[kGram + 3], xs[0], xs[3]);
      add(v[kCross + 0], xs[0], ow);
    } else if (s == 1) {
      add(v[kGram + 4], xs[1], xs[1]);
      add(v[kGram + 5], xs[1], xs[2]);
      add(v[kGram + 6], xs[1], xs[3]);
      add(v[kCross + 1], xs[1], ow);
    } else if (s == 2) {
      add(v[kGram + 7], xs[2], xs[2]);
      add(v[kGram + 8], xs[2], xs[3]);
      add(v[kCross + 2], xs[2], ow);
    } else {
      add(v[kGram + 9], xs[3], xs[3]);
      add(v[kCross + 3], xs[3], ow);
      add(v[kOutW], ow, ow);
      add(v[kOut], o, o);
    }
  }
}

// Leaves in each lane of a warp the warp's total of the sum that has the lane's number: half of the
// sums change places at each step, so that 31 exchanges do for all 32.
__device__ __forceinline__ float warp_totals(float (&v)[kSums], int32_t lane) {
#pragma unroll
  for (int off = kSums / 2; off > 0; off >>= 1) {
    const bool high = (lane & off) != 0;
#pragma unroll
    for (int i = 0; i < off; ++i) {
      const float give = high ? v[i] : v[i + off], keep = high ? v[i + off] : v[i];
      v[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, give, off);
    }
  }
  return v[0];
}

// Grid: [parts of the columns, rows].
__global__ __launch_bounds__(256, 4) void hc_plain_sums_kernel(OnecatHcPlainStepDesc a) {
  __shared__ float s_sum[8][kSums];
  const int32_t row = static_cast<int32_t>(blockIdx.y), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31, parts = static_cast<int32_t>(gridDim.x);
  const int32_t cols = a.hidden_size / parts, from = static_cast<int32_t>(blockIdx.x) * cols;
  float v[kSums];
  add_columns(a, row, from, from + cols, 8, v);
  s_sum[warp][lane] = warp_totals(v, lane);
  __syncthreads();
  if (warp == 0) {
    float t = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) t += s_sum[w][lane];
    a.sums_fp32[(static_cast<int64_t>(row) * parts + blockIdx.x) * kSums + lane] = t;
  }
}

// What a row's sums say: the weights of the streams, those of the output, and the size of the result.
__device__ __forceinline__ void weigh(const OnecatHcPlainStepDesc& a, int32_t row, const float* s_all,
                                      bool keep_post, float* s_add, float* s_pre, float& s_inv) {
  const float n = 1.0f / static_cast<float>(a.hidden_size);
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
    if (keep_post) {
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

// Adds the output to the streams and writes the next input, for every `step`-th pair of columns.
__device__ __forceinline__ void write_columns(const OnecatHcPlainStepDesc& a, int32_t row, int32_t first,
                                              int32_t end, int32_t step, const float* s_add,
                                              const float* s_pre, float s_inv) {
  const int32_t h = a.hidden_size;
  float* x = a.streams_fp32 + static_cast<int64_t>(row) * S * h;
  const __half* out = static_cast<const __half*>(a.block_out_fp16);
  const __half* out_w = static_cast<const __half*>(a.out_norm_w_fp16);
  const __half* in_w = static_cast<const __half*>(a.in_norm_w_fp16);
  __half* to = static_cast<__half*>(a.out_fp16) + static_cast<int64_t>(row) * h;
  for (int32_t d = first; d < end; d += step) {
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

// Grid: [slices of the columns, rows].
__global__ __launch_bounds__(256, 4) void hc_plain_write_kernel(OnecatHcPlainStepDesc a,
                                                                int32_t parts) {
  __shared__ float s_sum[8][kSums];
  __shared__ float s_all[kSums];
  __shared__ float s_add[S], s_pre[S], s_inv;
  const int32_t row = static_cast<int32_t>(blockIdx.y), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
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
  if (tid == 0) weigh(a, row, s_all, blockIdx.x == 0, s_add, s_pre, s_inv);
  __syncthreads();
  const int32_t pairs = a.hidden_size / 2 / static_cast<int32_t>(gridDim.x);
  const int32_t first = static_cast<int32_t>(blockIdx.x) * pairs;
  write_columns(a, row, first + tid, first + pairs, 256, s_add, s_pre, s_inv);
}

// Grid: [rows]. A whole row in one block.
constexpr int kRowThreads = 512;
constexpr int kRowWarps = kRowThreads / 32;
constexpr unsigned int kMostWholeRows = 80;  // One for each SM of the device.
__global__ __launch_bounds__(kRowThreads, 1) void hc_plain_row_kernel(OnecatHcPlainStepDesc a) {
  __shared__ float s_sum[kRowWarps][kSums];
  __shared__ float s_all[kSums];
  __shared__ float s_add[S], s_pre[S], s_inv;
  const int32_t row = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  float v[kSums];
  add_columns(a, row, 0, a.hidden_size, kRowWarps, v);
  s_sum[warp][lane] = warp_totals(v, lane);
  __syncthreads();
  if (warp == 0) {
    float t = 0.0f;
#pragma unroll
    for (int w = 0; w < kRowWarps; ++w) t += s_sum[w][lane];
    s_all[lane] = t;
  }
  __syncthreads();
  if (tid == 0) weigh(a, row, s_all, true, s_add, s_pre, s_inv);
  __syncthreads();
  write_columns(a, row, tid, a.hidden_size / 2, kRowThreads, s_add, s_pre, s_inv);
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
  if (rows <= kMostWholeRows) {
    hc_plain_row_kernel<<<rows, kRowThreads, 0, cs>>>(*desc);
  } else {
    constexpr int32_t parts = 12;
    hc_plain_sums_kernel<<<dim3(parts, rows), 256, 0, cs>>>(*desc);
    hc_plain_write_kernel<<<dim3(3, rows), 256, 0, cs>>>(*desc, parts);
  }
  return check_kernel_launch(what);
}
