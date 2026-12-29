// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What the heads of a latent attention give, for a short step (1 <= M <= 32): each head's latent times the
// matrix of that head, and every number of the result times the sigmoid of its gate.
//
// A block has 32 outputs of a head, a warp 8 of them and half of the columns. The weight is the MMA operand
// A; sums over the columns are FP32. STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include <cuda_runtime.h>

#include "dense_tc_mma_sm70.cuh"
#include "onecat/ops.h"
#include "runtime/internal.hpp"

namespace {

using onecat::sm70::MmaAcc8;
using onecat::sm70::dense_tc::mma_chunk_fp16;
using onecat::sm70::dense_tc::sum_quad_pairs;

constexpr int kOuts = 32;    // of a block
constexpr int kWindow = 64;  // columns that a warp reads at a time

template <int Groups>
__global__ __launch_bounds__(256, Groups == 4 ? 2 : 4) void head_values_gated_kernel(
    const half* __restrict__ latents, const half* __restrict__ weight, const half* __restrict__ gate,
    half* __restrict__ out, int rows, int heads, int width, int cols) {
  __shared__ float partial[2][Groups * 8][kOuts + 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, part = warp >> 2;
  const int quad = (lane >> 2) & 3, j = (lane & 3) + ((lane >> 4) & 1) * 4;
  const int head = blockIdx.y, first = blockIdx.x * kOuts;
  const int row = (warp & 3) * 8 + j;  // of the block's outputs
  const half* const w = weight + (static_cast<size_t>(head) * width + first + row) * cols + quad * 16;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

  MmaAcc8 sum[Groups];
#pragma unroll
  for (int g = 0; g < Groups; ++g) sum[g].zero();
#pragma unroll 1
  for (int k = part * kWindow; k < cols; k += 2 * kWindow) {
    const uint4* wp = reinterpret_cast<const uint4*>(w + k);
    const uint4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      const int token = g * 8 + j;
      uint4 x0 = zero, x1 = zero;
      if (token < rows) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            latents + (static_cast<size_t>(token) * heads + head) * cols + k + quad * 16);
        x0 = __ldg(xp);
        x1 = __ldg(xp + 1);
      }
      mma_chunk_fp16(sum[g], w0, w1, x0, x1);
    }
  }
  const int at = (warp & 3) * 8 + 4 * ((lane >> 4) & 1) + (lane & 1), t = 2 * ((lane >> 1) & 1);
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    MmaAcc8& s = sum[g];
    s.v0 = sum_quad_pairs(s.v0); s.v1 = sum_quad_pairs(s.v1); s.v2 = sum_quad_pairs(s.v2); s.v3 = sum_quad_pairs(s.v3);
    s.v4 = sum_quad_pairs(s.v4); s.v5 = sum_quad_pairs(s.v5); s.v6 = sum_quad_pairs(s.v6); s.v7 = sum_quad_pairs(s.v7);
    if (quad == 0) {
      float(*to)[kOuts + 1] = &partial[part][g * 8 + t];
      to[0][at] = s.v0; to[1][at] = s.v1; to[0][at + 2] = s.v2; to[1][at + 2] = s.v3;
      to[4][at] = s.v4; to[5][at] = s.v5; to[4][at + 2] = s.v6; to[5][at + 2] = s.v7;
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int e = threadIdx.x; e < rows * kOuts; e += 256) {
    const int token = e / kOuts, c = e % kOuts;
    const size_t place = (static_cast<size_t>(token) * heads + head) * width + first + c;
    const float open = 1.0f / (1.0f + __expf(-__half2float(__ldg(gate + place))));
    out[place] = __float2half_rn((partial[0][token][c] + partial[1][token][c]) * open);
  }
}

}  // namespace

extern "C" OnecatStatus onecat_attn_head_values_gated_fp16(const void* latents, const void* weight,
                                                           const void* gate, void* out, int32_t rows,
                                                           int32_t heads, int32_t width, int32_t cols,
                                                           OnecatStream stream) {
  const char* what = "onecat_attn_head_values_gated_fp16";
  if (rows == 0) return ONECAT_OK;
  const auto off = [](const void* p) { return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 15u) != 0; };
  if (rows < 0 || rows > 32 || heads <= 0 || width <= 0 || width % kOuts != 0 || cols <= 0 || cols % kWindow != 0 ||
      off(latents) || off(weight) || gate == nullptr || out == nullptr) {
    onecat::detail::set_last_error("%s: invalid args", what);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const auto kernel = rows <= 8 ? head_values_gated_kernel<1> : (rows <= 16 ? head_values_gated_kernel<2> : head_values_gated_kernel<4>);
  kernel<<<dim3(width / kOuts, heads), 256, 0, cs>>>(
      static_cast<const half*>(latents), static_cast<const half*>(weight), static_cast<const half*>(gate),
      static_cast<half*>(out), rows, heads, width, cols);
  return onecat::sm70::check_kernel_launch(what);
}
