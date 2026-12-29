// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// A matrix in the INT8 of the QPN8 kernels written out in FP16, row after row. The products of a long pass
// are twice as fast in FP16, and writing the largest matrix of a layer out takes a twentieth of its product.
//
// A block has 32 rows and the 128 columns that share a scale. STRICT HYGIENE: Zero Torch / Python / getenv.
// lmem == 0.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "onecat/ops.h"
#include "kernels/common/core_common.cuh"
#include "runtime/internal.hpp"

namespace {

constexpr int kRows = 32;
constexpr int kCols = 128;

__global__ __launch_bounds__(128, 8) void int8_qpn8_to_fp16_kernel(const uint4* __restrict__ codes,
                                                                   const half* __restrict__ scales,
                                                                   half* __restrict__ out, int rows, int cols) {
  __shared__ __align__(16) half s_out[kRows][kCols];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tile = blockIdx.x, part = blockIdx.y;
  const int row = (lane & 3) | (((lane >> 4) & 1) << 2) | (((lane >> 2) & 3) << 3);
  // The scales are kept 128 times as large.
  const float scale = __half2float(__ldg(scales + static_cast<size_t>(part) * rows + tile * kRows + row)) * (1.0f / 128.0f);
#pragma unroll
  for (int g = 2 * warp; g < 2 * warp + 2; ++g) {
    const uint4 c = __ldg(codes + (static_cast<size_t>(tile) * (cols >> 4) + part * 8 + g) * 32 + lane);
    const unsigned word[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int col = (i & 8) + ((i & 3) << 1) + ((i >> 2) & 1);
      const int code = static_cast<int>((word[i >> 2] >> (8 * (i & 3))) & 255u) - 128;
      s_out[row][g * 16 + col] = __float2half_rn(static_cast<float>(code) * scale);
    }
  }
  __syncthreads();
  const uint4* from = reinterpret_cast<const uint4*>(&s_out[0][0]);
#pragma unroll
  for (int i = threadIdx.x; i < kRows * kCols / 8; i += 128) {
    const int r = i / (kCols / 8), c = i % (kCols / 8);
    uint4* to = reinterpret_cast<uint4*>(out + static_cast<size_t>(tile * kRows + r) * cols + part * kCols);
    to[c] = from[i];
  }
}

}  // namespace

extern "C" OnecatStatus onecat_int8_qpn8_to_fp16(const void* codes, const void* scales_f16, void* out, int32_t n,
                                                 int32_t k, OnecatStream stream) {
  const char* what = "onecat_int8_qpn8_to_fp16";
  const auto off = [](const void* p) { return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 15u) != 0; };
  if (n <= 0 || n % kRows != 0 || k <= 0 || k % kCols != 0 || off(codes) || off(out) || scales_f16 == nullptr) {
    onecat::detail::set_last_error("%s: invalid args", what);
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  int8_qpn8_to_fp16_kernel<<<dim3(n / kRows, k / kCols), 128, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const uint4*>(codes), static_cast<const half*>(scales_f16), static_cast<half*>(out), n, k);
  return onecat::sm70::check_kernel_launch(what);
}
