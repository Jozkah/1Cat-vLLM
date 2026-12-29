// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The long passes of a latent attention with 8 heads on each of four ranks: one block takes the 32 heads of
// a token, so that the rows of its list are read once. Lists only, no window. The steps are those of
// mla_dcp_latent576_prefill_h64_kernel; here half of the warps score one half of a tile's keys, and each of
// the 16 warps sums 32 of the 512 columns.
#pragma once

#include "kernels/attention/mla_dcp_latent576_prefill.cuh"

namespace onecat::mla576_prefill {

using namespace onecat::mla_detail;

// ks[32][512], kr[32][64] or ps[32][36] in its place, four partial scores [32][32], the rows of the list.
constexpr int kM576PrefillH32Smem = 32 * 512 * static_cast<int>(sizeof(__half)) + 32 * 64 * static_cast<int>(sizeof(__half)) +
                                    4 * 32 * 32 * static_cast<int>(sizeof(float)) + 2048 * static_cast<int>(sizeof(int32_t));

// A tile's keys and the scales of their latents, on the way from the cache.
struct M576PfTile {
  uint4 raw0, raw1, rope;
  float sc0, sc1;
};

static __device__ __forceinline__ M576PfTile m576_pf_fetch(const int32_t* rows, int32_t count, int tid,
                                                           const int8_t* __restrict__ latents,
                                                           const float* __restrict__ scales,
                                                           const __half* __restrict__ ropes) {
  const uint4 none = make_uint4(0u, 0u, 0u, 0u);
  M576PfTile t{none, none, none, 0.0f, 0.0f};
  const int warp = tid >> 5, lane = tid & 31;
  if (warp < count) {
    const int64_t row = rows[warp];
    t.raw0 = __ldg(reinterpret_cast<const uint4*>(latents + row * 512 + lane * 16));
    t.sc0 = __ldg(scales + row * 8 + (lane >> 2));
  }
  if (warp + 16 < count) {
    const int64_t row = rows[warp + 16];
    t.raw1 = __ldg(reinterpret_cast<const uint4*>(latents + row * 512 + lane * 16));
    t.sc1 = __ldg(scales + row * 8 + (lane >> 2));
  }
  if (tid < 256 && (tid >> 3) < count) {
    t.rope = __ldg(reinterpret_cast<const uint4*>(ropes + static_cast<int64_t>(rows[tid >> 3]) * 64 + (tid & 7) * 8));
  }
  return t;
}

template <bool UseP2p>
__global__ __launch_bounds__(512, 1) void mla_dcp_latent576_prefill_h32_kernel(
    const __half* __restrict__ q_fp16, const int8_t* __restrict__ c_kv_cache_i8,
    const float* __restrict__ c_kv_scales_fp32, const __half* __restrict__ k_rope_cache_fp16,
    const int32_t* __restrict__ block_table, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ topk_indices, void* __restrict__ out_local_fp16,
    float* __restrict__ lse_local_fp32, MlaP2pPeers4 peers, int64_t peer_stride_bytes, int32_t num_tokens,
    int32_t token_offset, int32_t max_blocks_per_seq, int32_t block_size, int32_t topk, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block, float softmax_scale) {
  constexpr int G = 8;      // heads of a rank
  constexpr int H = 4 * G;  // of the block
  constexpr int D = 512, R = 64, QDIM = 576, KC = 32, NT = 512, PLD = 36;
  constexpr float kLog2E = 1.4426950408889634f, kLn2 = 0.6931471805599453f;

  extern __shared__ __align__(128) unsigned char dsm[];
  __half* ks = reinterpret_cast<__half*>(dsm);
  __half* kr = ks + KC * D;
  __half* ps = kr;
  float* s_qk = reinterpret_cast<float*>(kr + KC * R);
  int32_t* s_comp_rows = reinterpret_cast<int32_t*>(s_qk + 4 * H * KC);
  __shared__ float run_m[H], run_l[H], alpha_sh[H];
  __shared__ int32_t s_wcnt[16];
  __shared__ int32_t s_lcomp;
  __shared__ unsigned any_rescale;
  __shared__ MlaP2pPeers4 s_peers;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;

  // 1. The rows of the list that this rank has.
  {
    const int32_t seq = __ldg(token_to_seq + tok), pos = __ldg(positions + token_offset + tok);
    const int32_t kv_lim = (seq >= 0 && pos >= 0) ? (pos + 1) : 0;
    if (tid == 0) {
      if (kv_lim == 0) s_lcomp = 0;
      if constexpr (UseP2p) s_peers = peers;
    }
    if (kv_lim > 0) {
      m576_pf_compact_topk_2048(tid, warp, lane, tok, seq, kv_lim, max_blocks_per_seq, block_size, topk, dcp_rank,
                                virtual_dummy_block, phys_dummy_block, block_table, topk_indices, s_wcnt, s_comp_rows,
                                s_lcomp);
    }
  }
  __syncthreads();
  const int32_t tot_k = s_lcomp;

  // Where rank g has the sums of this block and their weights.
  const auto out_of = [&](int g) {
    auto* base = static_cast<uint8_t*>(UseP2p ? s_peers.out[g] : out_local_fp16);
    return reinterpret_cast<__half*>(base + static_cast<int64_t>(UseP2p ? dcp_rank : g) * peer_stride_bytes) +
           static_cast<size_t>(tok) * G * D;
  };
  const auto put_lse = [&](int h, float v) {
    const int g = h >> 3;
    auto* base = reinterpret_cast<uint8_t*>(UseP2p ? s_peers.lse[g] : lse_local_fp32);
    float* to = reinterpret_cast<float*>(base + static_cast<int64_t>(UseP2p ? dcp_rank : g) * peer_stride_bytes) +
                static_cast<size_t>(tok) * G + (h & 7);
    if (UseP2p && g != dcp_rank) mla_st_cg_f32(to, v);
    else *to = v;
  };
  const auto put_out = [&](int r, int c8, uint4 v) {
    const int g = r >> 3;
    uint4* to = reinterpret_cast<uint4*>(out_of(g) + (r & 7) * D + c8);
    if (UseP2p && g != dcp_rank) mla_st_cg_v4(to, v);
    else *to = v;
  };
  if (tot_k == 0) {
    if (tid < H) put_lse(tid, -1e30f);
    for (int i = tid; i < H * (D / 8); i += NT) put_out(i >> 6, (i & 63) << 3, make_uint4(0u, 0u, 0u, 0u));
    return;
  }

  const int quad = (lane >> 2) & 3, in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1), r_odd = r_even + 2;
  const int wk = warp & 7, half_of = warp >> 3;
  const int d0 = wk * 64, r0 = wk * 8;
  const float scale_l2 = softmax_scale * kLog2E;

  // 2. The queries of the 32 heads, through ks and kr into the registers. Peers are read in turns.
  uint4 q_reg[8], qr_reg;
  {
    const auto q_of = [&](int r, int c) {
      const int g = r >> 3;
      const size_t row = UseP2p ? static_cast<size_t>(token_offset + tok) : static_cast<size_t>(g) * num_tokens + tok;
      const auto* from = reinterpret_cast<const uint4*>((UseP2p ? s_peers.q[g] : q_fp16) + (row * G + (r & 7)) * QDIM + c);
      return (UseP2p && g != dcp_rank) ? mla_ld_cg_v4(from) : __ldg(from);
    };
    const int turn = UseP2p ? dcp_rank : 0;
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + (u ^ turn) * NT;
      v[u] = q_of(i >> 6, (i & 63) << 3);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + (u ^ turn) * NT, r = i >> 6;
      *reinterpret_cast<uint4*>(ks + r * D + (((i & 63) << 3) ^ m576_pf_swz(r))) = v[u];
    }
    if (tid < 256) {
      const int r = tid >> 3, rc = (tid & 7) << 3;
      *reinterpret_cast<uint4*>(kr + r * R + (rc ^ m576_pf_swz(r))) = q_of(r, D + rc);
    }
    __syncthreads();
    const int mine = quad * 8 + in_quad, sw = m576_pf_swz(mine);
#pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] = m576_pf_lds_v4(ks + mine * D + ((d0 + i * 8) ^ sw));
    qr_reg = m576_pf_lds_v4(kr + mine * R + (r0 ^ sw));
    __syncthreads();
  }
  if (tid < H) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }
  float o[4][8];
#pragma unroll
  for (int hm = 0; hm < 4; ++hm)
#pragma unroll
    for (int i = 0; i < 8; ++i) o[hm][i] = 0.0f;
  M576PfTile tile = m576_pf_fetch(s_comp_rows, min(KC, tot_k), tid, c_kv_cache_i8, c_kv_scales_fp32, k_rope_cache_fp16);

  for (int32_t kb = 0; kb < tot_k; kb += KC) {
    const int32_t count = min(KC, tot_k - kb);
    // Keys that are not there have a scale of zero.
    const int flip = (lane & 4) ? 8 : 0;
    m576_pf_dequant_i8x16_store(tile.raw0, warp < count ? tile.sc0 : 0.0f, ks + warp * D, lane << 4, m576_pf_swz(warp), flip);
    m576_pf_dequant_i8x16_store(tile.raw1, warp + 16 < count ? tile.sc1 : 0.0f, ks + (warp + 16) * D, lane << 4,
                                m576_pf_swz(warp + 16), flip);
    if (tid < 256) {
      const int rj = tid >> 3;
      *reinterpret_cast<uint4*>(kr + rj * R + (((tid & 7) << 3) ^ m576_pf_swz(rj))) = tile.rope;
    }
    __syncthreads();

    // 3. Scores: 64 columns of the latents and 8 of the rotated parts in a warp, for 16 of the 32 keys.
    const int he = quad * 8 + r_even, ho = quad * 8 + r_odd;
    float* const to_e = s_qk + (wk & 3) * H * KC + he * KC;
    float* const to_o = s_qk + (wk & 3) * H * KC + ho * KC;
#pragma unroll 1
    for (int b = 0; b < 2; ++b) {
      const int kb0 = (half_of * 2 + b) * 8, kr0 = kb0 + in_quad, sw = m576_pf_swz(kr0);
      const __half* const kp = ks + kr0 * D;
      float s[8] = {};
      if (kb0 < count) {
        uint4 k_now = m576_pf_lds_v4(kp + (d0 ^ sw));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint4 k_next = i < 7 ? m576_pf_lds_v4(kp + ((d0 + i * 8 + 8) ^ sw)) : m576_pf_lds_v4(kr + kr0 * R + (r0 ^ sw));
          mla_mma_m8n8k4_rc(s, q_reg[i].x, q_reg[i].y, k_now.x, k_now.y);
          mla_mma_m8n8k4_rc(s, q_reg[i].z, q_reg[i].w, k_now.z, k_now.w);
          k_now = k_next;
        }
        mla_mma_m8n8k4_rc(s, qr_reg.x, qr_reg.y, k_now.x, k_now.y);
        mla_mma_m8n8k4_rc(s, qr_reg.z, qr_reg.w, k_now.z, k_now.w);
      }
      const int c0 = kb0 + (lane & 2), se = m576_pf_qk_swz(he), so = m576_pf_qk_swz(ho);
      float2* const p[4] = {reinterpret_cast<float2*>(to_e + (c0 ^ se)), reinterpret_cast<float2*>(to_o + (c0 ^ so)),
                            reinterpret_cast<float2*>(to_e + ((c0 + 4) ^ se)), reinterpret_cast<float2*>(to_o + ((c0 + 4) ^ so))};
      if (wk < 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) *p[i] = make_float2(s[2 * i], s[2 * i + 1]);
      }
      __syncthreads();
      if (wk >= 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 v = *p[i];
          *p[i] = make_float2(v.x + s[2 * i], v.y + s[2 * i + 1]);
        }
      }
    }
    if (tid == 0) any_rescale = 0u;
    __syncthreads();

    // 4. The softmax as it goes, two heads in a warp.
    {
      const int h = warp * 2 + (lane >> 4), k2 = (lane & 15) << 1;
      float v0 = -INFINITY, v1 = -INFINITY;
      if (k2 < count) {
        const int off = h * KC + (k2 ^ m576_pf_qk_swz(h));
        float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 p = *reinterpret_cast<const float2*>(s_qk + i * H * KC + off);
          sum.x += p.x;
          sum.y += p.y;
        }
        v0 = sum.x * scale_l2;
        if (k2 + 1 < count) v1 = sum.y * scale_l2;
      }
      float top = fmaxf(v0, v1);
#pragma unroll
      for (int sh = 8; sh > 0; sh >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, sh));
      const float m_old = run_m[h], l_old = run_l[h];
      const float m_new = (l_old > 0.0f) ? fmaxf(m_old, top) : top;
      const float e0 = k2 < count ? m576_pf_ex2(v0 - m_new) : 0.0f;
      const float e1 = k2 + 1 < count ? m576_pf_ex2(v1 - m_new) : 0.0f;
      *reinterpret_cast<half2*>(ps + h * PLD + k2) = __floats2half2_rn(e0, e1);
      float all = e0 + e1;
#pragma unroll
      for (int sh = 8; sh > 0; sh >>= 1) all += __shfl_xor_sync(0xFFFFFFFFu, all, sh);
      if ((lane & 15) == 0) {
        const bool higher = l_old > 0.0f && m_new > m_old;
        const float a = higher ? m576_pf_ex2(m_old - m_new) : 1.0f;
        if (higher) any_rescale = 1u;
        alpha_sh[h] = a;
        run_l[h] = l_old * a + all;
        run_m[h] = m_new;
      }
    }
    __syncthreads();

    // 5. The next tile is on its way while the values are summed.
    const int32_t next = kb + KC;
    tile = m576_pf_fetch(s_comp_rows + next, max(0, min(KC, tot_k - next)), tid, c_kv_cache_i8, c_kv_scales_fp32,
                         k_rope_cache_fp16);
    if (any_rescale) {
#pragma unroll
      for (int hm = 0; hm < 4; ++hm) {
        const float ae = alpha_sh[hm * 8 + r_even], ao = alpha_sh[hm * 8 + r_odd];
        o[hm][0] *= ae; o[hm][1] *= ae; o[hm][4] *= ae; o[hm][5] *= ae;
        o[hm][2] *= ao; o[hm][3] *= ao; o[hm][6] *= ao; o[hm][7] *= ao;
      }
    }
    // Four keys at a time. Those past the last one have a weight of zero.
    const int col = d0 + half_of * 32 + quad * 8 + ((lane & 16) >> 2);
#pragma unroll 1
    for (int k = 0; k < count; k += 4) {
      const int row = k + (lane & 3);
      const uint2 v = m576_pf_lds_v2(ks + row * D + (col ^ m576_pf_swz(row)));
#pragma unroll
      for (int hm = 0; hm < 4; ++hm) {
        const uint2 w = m576_pf_lds_v2(ps + (hm * 8 + in_quad) * PLD + k);
        mla_mma_m8n8k4_rr(o[hm], w.x, w.y, v.x, v.y);
      }
    }
    __syncthreads();
  }

  // 6. The sums over their weights, and the weights' logarithm for the ranks' sum.
  if (tid < H) {
    const float l = run_l[tid];
    alpha_sh[tid] = l > 0.0f ? __frcp_rn(l) : 0.0f;
    put_lse(tid, l > 0.0f ? run_m[tid] * kLn2 + logf(l) : -1e30f);
  }
  __syncthreads();
  const int col = d0 + half_of * 32 + quad * 8 + (lane & 2);
#pragma unroll
  for (int hm = 0; hm < 4; ++hm) {
    const int he = hm * 8 + r_even, ho = hm * 8 + r_odd;
    const float ie = alpha_sh[he], io = alpha_sh[ho];
    __half *e = ks + he * D, *f = ks + ho * D;
    const int se = (he & 7) << 3, so = (ho & 7) << 3;
    *reinterpret_cast<half2*>(e + (col ^ se)) = __floats2half2_rn(o[hm][0] * ie, o[hm][1] * ie);
    *reinterpret_cast<half2*>(e + ((col + 4) ^ se)) = __floats2half2_rn(o[hm][4] * ie, o[hm][5] * ie);
    *reinterpret_cast<half2*>(f + (col ^ so)) = __floats2half2_rn(o[hm][2] * io, o[hm][3] * io);
    *reinterpret_cast<half2*>(f + ((col + 4) ^ so)) = __floats2half2_rn(o[hm][6] * io, o[hm][7] * io);
  }
  __syncthreads();
  const int turn = UseP2p ? dcp_rank : 0;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i = tid + (u ^ turn) * NT, r = i >> 6, c8 = (i & 63) << 3;
    put_out(r, c8, *reinterpret_cast<const uint4*>(ks + r * D + (c8 ^ ((r & 7) << 3))));
  }
}

// Whether the kernel takes a pass: 8 heads on each of four ranks and lists alone.
inline bool m576_prefill_h32_fits(const OnecatMlaDcpLatent576AttnDesc* d) {
  return d->local_q_heads == 8 && d->dcp_size == 4 && d->topk > 0 && d->topk <= 2048 &&
         (d->window_size <= 0 || d->win_ring_fp16 == nullptr) && d->block_table != nullptr && d->topk_indices != nullptr &&
         d->c_kv_cache_i8 != nullptr && d->c_kv_scales_fp32 != nullptr && d->k_rope_cache_fp16 != nullptr &&
         d->max_blocks_per_seq > 0 && d->block_size > 0;
}

template <bool UseP2p>
inline OnecatStatus launch_mla_dcp_latent576_prefill_h32(const OnecatMlaDcpLatent576AttnDesc* d, const MlaP2pPeers4& peers,
                                                         int device, cudaStream_t stream) {
  const char* what = "mla_dcp_latent576_prefill_h32";
  static std::atomic<uint32_t> ready{0u};
  const auto kernel = mla_dcp_latent576_prefill_h32_kernel<UseP2p>;
  const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
  if (bit == 0u || (ready.load(std::memory_order_acquire) & bit) == 0u) {
    OnecatStatus st = onecat::detail::check_cuda(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kM576PrefillH32Smem), what);
    if (st != ONECAT_OK) return st;
    st = onecat::detail::check_cuda(
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared), what);
    if (st != ONECAT_OK) return st;
    ready.fetch_or(bit, std::memory_order_release);
  }
  kernel<<<static_cast<unsigned>(d->num_tokens), 512, kM576PrefillH32Smem, stream>>>(
      static_cast<const __half*>(d->q_fp16), static_cast<const int8_t*>(d->c_kv_cache_i8), d->c_kv_scales_fp32,
      static_cast<const __half*>(d->k_rope_cache_fp16), d->block_table, d->token_to_seq, d->positions, d->topk_indices,
      d->out_local_fp16, d->lse_local_fp32, peers, d->peer_stride_bytes, d->num_tokens, d->token_offset,
      d->max_blocks_per_seq, d->block_size, d->topk, d->dcp_rank, d->virtual_dummy_block, d->phys_dummy_block,
      d->softmax_scale);
  return onecat::detail::check_cuda(cudaGetLastError(), what);
}

}  // namespace onecat::mla576_prefill
