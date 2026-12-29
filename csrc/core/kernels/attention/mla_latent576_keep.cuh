// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What a token's row leaves in the caches of an absorbed latent attention: the normed latent [512] and the
// rotated part [64]. A block of 256 threads for a row; part of the kernels that also turn the queries.
#pragma once

#include "kernels/common/core_common.cuh"

#include <cstdint>

namespace onecat::mla576_keep {

struct Keep {
  const __half* kv_a_raw;
  const __half* kv_norm_w;
  __half* kv_normed_out;
  __half* win_ring_fp16;
  int8_t* c_kv_cache_i8;
  float* c_kv_scales_fp32;
  __half* k_rope_cache_fp16;
  const float* cos_sin_cache;
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* state_slots;
  const int32_t* positions;
  const int32_t* rope_rows;  // Rows of cos_sin_cache
  int32_t max_position, max_blocks_per_seq, block_size, win_ring_len;
  int32_t dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block, phys_dummy_block;
  int32_t write_paged, direct_ring_write;
  float norm_eps;
};

__device__ __forceinline__ int32_t own_block(const Keep& k, int32_t vb) {
  if (vb < 0) return -1;
  if (k.virtual_dummy_block > 0 && vb == k.virtual_dummy_block) return k.phys_dummy_block;
  if (k.dcp_mask == 0) return vb;
  return ((vb & k.dcp_mask) == k.dcp_rank) ? (vb >> k.dcp_shift) : -1;
}

// `s_kv` [576] and `s_red` [8] in shared memory, the first aligned to 16 bytes.
__device__ __forceinline__ void keep_row(const Keep& k, int32_t tok, __half* s_kv, float* s_red) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int32_t pos = __ldg(k.positions + tok);

  // 8 warps = 8 groups of 64 dims for c_kv[512].
  const __half* raw_row = k.kv_a_raw + static_cast<int64_t>(tok) * 576;
  const float2 xv = __half22float2(__ldg(reinterpret_cast<const half2*>(raw_row) + tid));
  const float sq = fmaf(xv.x, xv.x, xv.y * xv.y);
  const float tot_sq = onecat::sm70::block_reduce_sum<8>(sq, s_red);
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + k.norm_eps);
  const float2 wv = __half22float2(__ldg(reinterpret_cast<const half2*>(k.kv_norm_w) + tid));
  const half2 nh = __floats2half2_rn(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y);
  reinterpret_cast<half2*>(s_kv)[tid] = nh;

  // Warp 0 rotates k_rope[512..576] (interleaved -> half-split matching Q).
  if (warp == 0) {
    const int32_t at = min(max(__ldg(k.rope_rows + tok), 0), k.max_position - 1);
    const float* cs = k.cos_sin_cache + static_cast<int64_t>(at) * 64;
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    const float a = __half2float(__ldg(raw_row + 512 + lane * 2));
    const float b = __half2float(__ldg(raw_row + 512 + lane * 2 + 1));
    s_kv[512 + lane] = __float2half_rn(a * c - b * s);
    s_kv[512 + 32 + lane] = __float2half_rn(b * c + a * s);
  }
  __syncthreads();

  // Optional contiguous 576-dim FP16 write (`kv_normed_out` and/or `win_ring`).
  if (tid < 72) {  // 72 * 8 = 576 halfs
    const uint4 val = reinterpret_cast<const uint4*>(s_kv)[tid];
    if (k.kv_normed_out != nullptr) {
      reinterpret_cast<uint4*>(k.kv_normed_out + static_cast<int64_t>(tok) * 576)[tid] = val;
    }
    if (k.direct_ring_write != 0 && k.win_ring_fp16 != nullptr && pos >= 0) {
      const int32_t seq = __ldg(k.token_to_seq + tok);
      if (seq >= 0) {
        const int32_t slot = __ldg(k.state_slots + seq);
        if (slot >= 0) {
          __half* dst = k.win_ring_fp16 +
                        (static_cast<int64_t>(slot) * k.win_ring_len + (pos % k.win_ring_len)) * 576;
          reinterpret_cast<uint4*>(dst)[tid] = val;
        }
      }
    }
  }

  // Optional DCP-filtered paged write: per-64-group symmetric INT8 c_kv[512] + FP16 k_rope[64].
  if (k.write_paged == 0 || pos < 0 || k.c_kv_cache_i8 == nullptr || k.c_kv_scales_fp32 == nullptr ||
      k.k_rope_cache_fp16 == nullptr) {
    return;
  }
  const int32_t seq = __ldg(k.token_to_seq + tok);
  if (seq < 0) return;
  const int32_t lb = pos / k.block_size;
  if (lb < 0 || lb >= k.max_blocks_per_seq) return;
  const int32_t pb =
      own_block(k, __ldg(k.block_table + static_cast<int64_t>(seq) * k.max_blocks_per_seq + lb));
  if (pb < 0) return;
  const int64_t dst_row = static_cast<int64_t>(pb) * k.block_size + (pos - lb * k.block_size);

  // Each of the 8 warps quantizes its 64-element group of c_kv[512].
  const float2 nf = __half22float2(nh);
  const float amax = onecat::sm70::warp_reduce_max(fmaxf(fabsf(nf.x), fabsf(nf.y)));
  const float scale = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
  const float inv_scale = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = max(-127, min(127, __float2int_rn(nf.x * inv_scale)));
  const int32_t q1 = max(-127, min(127, __float2int_rn(nf.y * inv_scale)));
  reinterpret_cast<uint16_t*>(k.c_kv_cache_i8 + dst_row * 512 + warp * 64)[lane] =
      static_cast<uint16_t>((q0 & 0xFF) | ((q1 & 0xFF) << 8));
  if (lane == 0) k.c_kv_scales_fp32[dst_row * 8 + warp] = scale;
  if (tid < 8) {  // 8 * 8 = 64 halfs
    reinterpret_cast<uint4*>(k.k_rope_cache_fp16 + dst_row * 64)[tid] =
        reinterpret_cast<const uint4*>(s_kv + 512)[tid];
  }
}

}  // namespace onecat::mla576_keep
