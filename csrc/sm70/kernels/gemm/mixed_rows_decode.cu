// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The products of a short step (1 <= M <= 32) that belong together, in one launch: up to five matrices
// one below the other, each with an output of its own, in INT8 (in the order of the QPN8 kernels, which
// long steps read) or in FP16 (row-major). An INT8 matrix can hold a gate above what it gates, and then
// gives their product; and all of them can be two matrices side by side, with an input for each.
//
// A block computes 16 rows of an INT8 matrix or 8 of an FP16 one. In INT8 half a warp takes 128 columns,
// which share a scale, so that one wave of blocks reads all of a step's weights at the same time.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include <cuda_runtime.h>

#include "dense_tc_mma_sm70.cuh"
#include "fp8_gemm_common.cuh"
#include "onecat/ops.h"
#include "runtime/internal.hpp"

namespace {

using onecat::sm70::MmaAcc8;
using onecat::sm70::dense_tc::mma_chunk_fp16;
using onecat::sm70::dense_tc::sum_quad_pairs;
using onecat::sm70::fp8_detail::int8x8_to_u32x4_fast;

constexpr int kParts = 5;
constexpr int kGroup = 128;  // columns that share a scale
constexpr int kWindow = 64;  // columns that a warp reads at a time in FP16

struct Part {
  const void* w;      // codes, or FP16 numbers
  const half* scale;  // null: FP16
  const void* w1;     // the matrix beside it
  const half* scale1;
  void* out;
  int rows;
  int first;  // first block
  int gated;
  int fp32;
};

struct Pod {
  Part part[kParts];
  const half* a;
  const half* a1;
  int lda, lda1;
  int m, k, k0;
  int parts;
};

__device__ __forceinline__ void add_scaled(MmaAcc8& sum, const MmaAcc8& v, const float2 lo, const float2 hi) {
  sum.v0 = fmaf(v.v0, lo.x, sum.v0);
  sum.v1 = fmaf(v.v1, lo.y, sum.v1);
  sum.v2 = fmaf(v.v2, lo.x, sum.v2);
  sum.v3 = fmaf(v.v3, lo.y, sum.v3);
  sum.v4 = fmaf(v.v4, hi.x, sum.v4);
  sum.v5 = fmaf(v.v5, hi.y, sum.v5);
  sum.v6 = fmaf(v.v6, hi.x, sum.v6);
  sum.v7 = fmaf(v.v7, hi.y, sum.v7);
}

__device__ __forceinline__ float2 two(const half* p) { return __half22float2(__ldg(reinterpret_cast<const half2*>(p))); }

__device__ __forceinline__ float over_half_warps(float v) { return v + __shfl_xor_sync(0xFFFFFFFFu, v, 8); }

// Blocks on an SM at the least: as many as leave a thread the registers that it needs.
constexpr int blocks_per_sm(int warps, int groups) {
  const int registers = groups == 1 ? 64 : (groups == 2 ? 88 : 128);
  const int blocks = 65536 / (registers * warps * 32);
  return blocks > 0 ? blocks : 1;
}

template <int Warps, int Groups>
__global__ __launch_bounds__(Warps * 32, blocks_per_sm(Warps, Groups))
void mixed_rows_kernel(const __grid_constant__ Pod d) {
  __shared__ float partials[Warps][Groups * 8][17];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;
  const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
  int at = 0;
#pragma unroll
  for (int i = 1; i < kParts; ++i) {
    if (i < d.parts && static_cast<int>(blockIdx.x) >= d.part[i].first) at = i;
  }
  const Part& p = d.part[at];
  const int block = blockIdx.x - p.first;
  const bool int8 = p.scale != nullptr;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

  MmaAcc8 sum[Groups];
#pragma unroll
  for (int g = 0; g < Groups; ++g) sum[g].zero();

  if (int8) {
    // Quad pairs 0 and 2 have the block's first 8 rows, 1 and 3 the other 8, which of a gated matrix are
    // the rows that the first ones are the gate of.
    const int which = quad & 1;
    const int octet = p.gated ? block + which * (p.rows >> 4) : block * 2 + which;
    const int code_lane = ((octet & 3) << 2) | (lane & 3) | (lane & 16);
    const int pair = ((lane >> 1) & 1) << 1;
    const int groups0 = d.k0 / kGroup, groups = d.k / kGroup;
#pragma unroll 1
    for (int both = warp * 2; both < groups; both += Warps * 2) {
      // The two halves of a warp have to go on together: past an odd last group one computes it again for
      // nothing.
      const bool there = both + (quad >> 1) < groups;
      const int g = there ? both + (quad >> 1) : both;
      const bool beside = g >= groups0;
      const int own = beside ? g - groups0 : g;
      const int runs = (beside ? groups - groups0 : groups0) * 8;  // of 16 columns in a row
      const uint4* cp = static_cast<const uint4*>(beside ? p.w1 : p.w) + (static_cast<size_t>(octet >> 2) * runs + own * 8) * 32 + code_lane;
      const half* sp = (beside ? p.scale1 : p.scale) + static_cast<size_t>(own) * p.rows + octet * 8 + pair;
      const half* x = (beside ? d.a1 : d.a) + own * kGroup;
      const int ld = beside ? d.lda1 : d.lda;
      MmaAcc8 acc[Groups];
#pragma unroll
      for (int t = 0; t < Groups; ++t) acc[t].zero();
      uint4 next = __ldcs(cp);
      const float2 none = make_float2(0.0f, 0.0f);
      const float2 lo = there ? two(sp) : none, hi = there ? two(sp + 4) : none;
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const uint4 codes = next;
        if (step < 7) next = __ldcs(cp + (step + 1) * 32);
        unsigned b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(codes.x, codes.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(codes.z, codes.w), b4, b5, b6, b7);
#pragma unroll
        for (int t = 0; t < Groups; ++t) {
          const int token = t * 8 + j;
          uint4 x0 = zero, x1 = zero;
          if (token < d.m) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(token) * ld + step * 16);
            x0 = __ldg(xp);
            x1 = __ldg(xp + 1);
          }
          acc[t].mma(x0.x, x0.y, b0, b1);
          acc[t].mma(x0.z, x0.w, b2, b3);
          acc[t].mma(x1.x, x1.y, b4, b5);
          acc[t].mma(x1.z, x1.w, b6, b7);
        }
      }
#pragma unroll
      for (int t = 0; t < Groups; ++t) add_scaled(sum[t], acc[t], lo, hi);
    }
    const int token = ((lane >> 4) & 1) * 4 + (lane & 1), col = which * 8 + pair;
#pragma unroll
    for (int t = 0; t < Groups; ++t) {
      MmaAcc8& s = sum[t];
      s.v0 = over_half_warps(s.v0); s.v1 = over_half_warps(s.v1); s.v2 = over_half_warps(s.v2); s.v3 = over_half_warps(s.v3);
      s.v4 = over_half_warps(s.v4); s.v5 = over_half_warps(s.v5); s.v6 = over_half_warps(s.v6); s.v7 = over_half_warps(s.v7);
      if (quad < 2) {
        float* first = partials[warp][t * 8 + token];
        float* third = partials[warp][t * 8 + token + 2];
        first[col] = s.v0; first[col + 1] = s.v1; third[col] = s.v2; third[col + 1] = s.v3;
        first[col + 4] = s.v4; first[col + 5] = s.v5; third[col + 4] = s.v6; third[col + 5] = s.v7;
      }
    }
  } else {
    // Rows past the last one are computed from it and thrown away.
    const int row = min(block * 8 + j, p.rows - 1);
    const int windows0 = d.k0 / kWindow, windows = d.k / kWindow;
#pragma unroll 1
    for (int w = warp; w < windows; w += Warps) {
      const bool beside = w >= windows0;
      const int own = (beside ? w - windows0 : w) * kWindow + quad * 16;
      const uint4* wp = reinterpret_cast<const uint4*>(static_cast<const half*>(beside ? p.w1 : p.w) + static_cast<size_t>(row) * (beside ? d.k - d.k0 : d.k0) + own);
      const half* x = (beside ? d.a1 : d.a) + own;
      const int ld = beside ? d.lda1 : d.lda;
      const uint4 w0 = __ldcs(wp), w1 = __ldcs(wp + 1);
#pragma unroll
      for (int t = 0; t < Groups; ++t) {
        const int token = t * 8 + j;
        uint4 x0 = zero, x1 = zero;
        if (token < d.m) {
          const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(token) * ld);
          x0 = __ldg(xp);
          x1 = __ldg(xp + 1);
        }
        mma_chunk_fp16(sum[t], w0, w1, x0, x1);
      }
    }
    const int r = 4 * ((lane >> 4) & 1) + (lane & 1), token = 2 * ((lane >> 1) & 1);
#pragma unroll
    for (int t = 0; t < Groups; ++t) {
      MmaAcc8& s = sum[t];
      s.v0 = sum_quad_pairs(s.v0); s.v1 = sum_quad_pairs(s.v1); s.v2 = sum_quad_pairs(s.v2); s.v3 = sum_quad_pairs(s.v3);
      s.v4 = sum_quad_pairs(s.v4); s.v5 = sum_quad_pairs(s.v5); s.v6 = sum_quad_pairs(s.v6); s.v7 = sum_quad_pairs(s.v7);
      if (quad == 0) {
        float(*to)[17] = &partials[warp][t * 8 + token];
        to[0][r] = s.v0; to[1][r] = s.v1; to[0][r + 2] = s.v2; to[1][r + 2] = s.v3;
        to[4][r] = s.v4; to[5][r] = s.v5; to[4][r + 2] = s.v6; to[5][r + 2] = s.v7;
      }
    }
  }
  __syncthreads();

  const int tokens = min(d.m, Groups * 8);
  const int width = int8 && !p.gated ? 16 : 8;  // numbers of a token that the block gives
  const int outs = p.gated ? p.rows >> 1 : p.rows;
#pragma unroll 1
  for (int e = threadIdx.x; e < tokens * width; e += Warps * 32) {
    const int token = e / width, c = e - token * width, col = block * width + c;
    float value = 0.0f, up = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
      value += partials[w][token][c];
      if (p.gated) up += partials[w][token][c + 8];
    }
    if (col >= outs) continue;
    if (p.gated) value = value / (1.0f + __expf(-value)) * up;
    const size_t to = static_cast<size_t>(token) * outs + col;
    if (p.fp32) {
      static_cast<float*>(p.out)[to] = value;
    } else {
      static_cast<half*>(p.out)[to] = __float2half_rn(value);
    }
  }
}

template <int Warps>
void launch(const Pod& d, int blocks, cudaStream_t stream) {
  if (d.m <= 8) {
    mixed_rows_kernel<Warps, 1><<<blocks, Warps * 32, 0, stream>>>(d);
  } else if constexpr (Warps == 4) {
    if (d.m <= 16) {
      mixed_rows_kernel<4, 2><<<blocks, 128, 0, stream>>>(d);
    } else {
      mixed_rows_kernel<4, 4><<<blocks, 128, 0, stream>>>(d);
    }
  }
}

OnecatStatus bad(const char* why) {
  onecat::detail::set_last_error("onecat_gemm_mixed_rows: %s", why);
  return ONECAT_ERR_INVALID_ARG;
}

bool aligned(const void* p, uintptr_t to) { return (reinterpret_cast<uintptr_t>(p) & (to - 1)) == 0; }

}  // namespace

extern "C" OnecatStatus onecat_gemm_mixed_rows(const OnecatGemmMixedRowsDesc* desc, OnecatStream stream) {
  if (desc == nullptr) return bad("null desc");
  if (desc->m == 0) return ONECAT_OK;
  const bool two = desc->a1 != nullptr;
  Pod d{};
  d.m = desc->m;
  d.k = desc->k;
  d.k0 = two ? desc->k0 : d.k;
  if (d.m < 0 || d.m > 32 || d.k0 <= 0 || d.k < d.k0 || (two && d.k == d.k0)) return bad("1 <= m <= 32 and 0 < k0 < k needed");
  d.a = static_cast<const half*>(desc->a);
  d.a1 = static_cast<const half*>(desc->a1);
  if (d.a == nullptr || !aligned(d.a, 16) || !aligned(d.a1, 16)) return bad("input");
  d.lda = d.k0;
  d.lda1 = d.k - d.k0;
  d.parts = desc->num_parts;
  if (d.parts < 1 || d.parts > kParts) return bad("1 to 5 matrices needed");
  int blocks = 0;
  for (int i = 0; i < d.parts; ++i) {
    Part& p = d.part[i];
    p.w = desc->weights[i];
    p.scale = static_cast<const half*>(desc->scales[i]);
    p.w1 = desc->weights1[i];
    p.scale1 = static_cast<const half*>(desc->scales1[i]);
    p.out = desc->outputs[i];
    p.rows = desc->rows[i];
    p.gated = (desc->gated >> i) & 1;
    p.fp32 = (desc->out_fp32 >> i) & 1;
    p.first = blocks;
    const bool int8 = p.scale != nullptr;
    if (p.w == nullptr || !aligned(p.w, 16) || !aligned(p.w1, 16) || p.rows <= 0 || two != (p.w1 != nullptr) ||
        (two && int8 != (p.scale1 != nullptr)) || !aligned(p.scale, 4) || !aligned(p.scale1, 4)) {
      return bad("weight");
    }
    const int cols = int8 ? kGroup : kWindow;
    if (d.k0 % cols != 0 || d.k % cols != 0 || (int8 && p.rows % 32 != 0) || (p.gated && !int8)) return bad("shape of a weight");
    if (p.out == nullptr || !aligned(p.out, p.fp32 ? 4 : 2)) return bad("output");
    blocks += int8 ? p.rows / 16 : (p.rows + 7) / 8;
  }

  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, "onecat_gemm_mixed_rows");
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  // The fastest by measurement on V100-SXM2: in a short step as many as let one round of the loop, or two
  // that are full, take all groups; with more tokens fewer blocks fit an SM.
  const int groups = d.k / kGroup;
  int warps = desc->warps;
  if (warps == 0) warps = d.m > 8 || groups <= 8 ? 4 : (groups % 24 == 0 ? 12 : 8);
  if (warps != 4 && (d.m > 8 || (warps != 8 && warps != 12))) return bad("4 warps, or for up to 8 tokens 8 or 12");
  if (warps == 4) {
    launch<4>(d, blocks, cs);
  } else if (warps == 8) {
    launch<8>(d, blocks, cs);
  } else {
    launch<12>(d, blocks, cs);
  }
  return onecat::sm70::check_kernel_launch("mixed_rows_kernel");
}
