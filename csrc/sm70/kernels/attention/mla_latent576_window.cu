// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Long passes of a latent attention over the last `window` tokens. Every rank has the rows of the pass itself,
// since it computes them all, so with the rows before the pass it can take its own heads by itself: no
// queries and no partial sums go from rank to rank, and one block takes four tokens, which read almost
// the same rows. STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "kernels/attention/mla_dcp_latent576_prefill.cuh"
#include "onecat/ops_attention_mla.h"

namespace {

using namespace onecat::mla_detail;
using namespace onecat::mla576_prefill;

constexpr int kHeads = 16, kTokens = 4, kQueries = kHeads * kTokens;
constexpr int kLatent = 512, kRope = 64, kRow = kLatent + kRope;
constexpr int kKeys = 32, kThreads = 512, kInRegs = 5;
constexpr int kWeights = 36;  // a row of the weights: 32 and what keeps the rows off the same bank
// Keys [32][512], their rotated parts [32][64] or the weights [64][36], four partial scores [64][32], and the
// parts of every thread's queries that its registers have no room for.
constexpr int kSmem = 32 * 512 * 2 + 64 * kWeights * 2 + 4 * 64 * 32 * 4 + (8 - kInRegs) * 512 * 16;

struct WindowArgs {
  const __half* q;
  const __half* rows;     // of the pass
  const __half* earlier;  // [requests, window, 576], the last row is the one before the pass
  const float* sink;
  __half* out;
  const int32_t* token_to_seq;
  const int32_t* starts;
  const int32_t* positions;
  int32_t tokens, window;
  float scale;
};

struct KeyRows {
  uint4 a, rope;
};

// The tokens g to end of the block, which are of one request.
struct Part {
  const __half* rows[2];  // Where position 0 would be: among the pass's rows, and among those before it.
  int32_t from;           // The position at which the pass begins.
  int32_t pos;            // Of token g.
  int32_t g, end, k_lo, k_end;
};

// The thread's number, asked for again. What a step works out from it stays in that step: the compiler moves
// what it can out of the loop over the keys, where the registers have no room for it.
__device__ __forceinline__ int here() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

__global__ __launch_bounds__(kThreads, 1) void latent576_window_kernel(WindowArgs p) {
  constexpr float kLog2E = 1.4426950408889634f;
  extern __shared__ __align__(128) unsigned char dsm[];
  __half* ks = reinterpret_cast<__half*>(dsm);
  __half* kr = ks + kKeys * kLatent;
  __half* ps = kr;
  float* s_qk = reinterpret_cast<float*>(kr + kQueries * kWeights);
  uint4* s_q = reinterpret_cast<uint4*>(s_qk + 4 * kQueries * kKeys);
  __shared__ float run_m[kQueries], run_l[kQueries], alpha[kQueries];
  __shared__ unsigned any_rescale;
  __shared__ Part of;

  const int32_t tok0 = static_cast<int32_t>(blockIdx.x) * kTokens;
  const int tokens = min(kTokens, p.tokens - tok0);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int quad = (lane >> 2) & 3, in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int wm = warp >> 3, wk = warp & 7, d0 = wk * 64, r0 = wk * 8;

  // 1. The queries: 32 at a time through ks and kr, six of eight parts of each into the registers.
  uint4 q_reg[kInRegs], qr_reg;
#pragma unroll
  for (int hp = 0; hp < 2; ++hp) {
    const __half* const from = p.q + (static_cast<int64_t>(tok0) * kHeads + hp * 32) * kRow;
    const int there = tokens * kHeads - hp * 32;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * kThreads, r = i >> 6, c = (i & 63) << 3;
      *reinterpret_cast<uint4*>(ks + r * kLatent + (c ^ m576_pf_swz(r))) =
          r < there ? __ldg(reinterpret_cast<const uint4*>(from + r * kRow + c)) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 256) {
      const int r = tid >> 3, c = (tid & 7) << 3;
      *reinterpret_cast<uint4*>(kr + r * kRope + (c ^ m576_pf_swz(r))) =
          r < there ? __ldg(reinterpret_cast<const uint4*>(from + r * kRow + kLatent + c)) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    if (wm == hp) {
      const int mine = quad * 8 + in_quad, sw = m576_pf_swz(mine);
#pragma unroll
      for (int i = 0; i < kInRegs; ++i) q_reg[i] = m576_pf_lds_v4(ks + mine * kLatent + ((d0 + i * 8) ^ sw));
#pragma unroll
      for (int i = kInRegs; i < 8; ++i) s_q[(i - kInRegs) * kThreads + tid] = m576_pf_lds_v4(ks + mine * kLatent + ((d0 + i * 8) ^ sw));
      qr_reg = m576_pf_lds_v4(kr + mine * kRope + (r0 ^ sw));
    }
    __syncthreads();
  }
  if (tid < kQueries) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }
  float o[4][2][8];
#pragma unroll
  for (int hm = 0; hm < 4; ++hm)
#pragma unroll
    for (int dn = 0; dn < 2; ++dn)
#pragma unroll
      for (int i = 0; i < 8; ++i) o[hm][dn][i] = 0.0f;

  // 2. One request after the other; nearly every block has tokens of one only.
  if (tid == 0) of.end = 0;
  __syncthreads();
  while (of.end < min(kTokens, p.tokens - static_cast<int32_t>(blockIdx.x) * kTokens)) {
    __syncthreads();
    if (threadIdx.x == 0) {
      const int g = of.end;
      const int32_t seq = __ldg(p.token_to_seq + tok0 + g);
      int end = g + 1;
      while (end < tokens && __ldg(p.token_to_seq + tok0 + end) == seq) ++end;
      const int32_t first = seq >= 0 ? __ldg(p.starts + seq) : 0;
      const int32_t from = seq >= 0 ? __ldg(p.positions + first) : -1;
      of.rows[0] = p.rows + static_cast<int64_t>(first - from) * kRow;
      of.rows[1] = p.earlier + (static_cast<int64_t>(seq) * p.window + p.window - from) * kRow;
      of.from = from;
      of.pos = from + (tok0 + g - first);
      of.k_lo = max(0, of.pos - p.window + 1);
      of.k_end = from >= 0 ? of.pos + (end - g) : 0;
      of.g = g;
      of.end = end;
    }
    __syncthreads();
    const auto part_of = [&](int32_t kb, int i) {
      const int32_t k = kb + (i >> 6);
      if (k >= of.k_end) return make_uint4(0u, 0u, 0u, 0u);
      return __ldg(reinterpret_cast<const uint4*>(of.rows[k < of.from] + static_cast<int64_t>(k) * kRow + ((i & 63) << 3)));
    };
    const auto fetch = [&](int32_t kb) {
      KeyRows t{part_of(kb, tid), make_uint4(0u, 0u, 0u, 0u)};
      const int32_t k = kb + (tid >> 3);
      if (tid < 256 && k < of.k_end) {
        t.rope = __ldg(reinterpret_cast<const uint4*>(of.rows[k < of.from] + static_cast<int64_t>(k) * kRow + kLatent + ((tid & 7) << 3)));
      }
      return t;
    };
    const auto put_part = [&](int i, uint4 v) {
      const int r = i >> 6;
      *reinterpret_cast<uint4*>(ks + r * kLatent + (((i & 63) << 3) ^ m576_pf_swz(r))) = v;
    };

    KeyRows tile = fetch(of.k_lo);
    for (int32_t kb = of.k_lo; kb < of.k_end; kb += kKeys) {
      const int count = min(kKeys, of.k_end - kb);
      {
        const int me = here();
        // Each part is asked for before the one ahead of it is needed; more at a time has no room.
        const uint4 b = part_of(kb, me + kThreads);
        put_part(me, tile.a);
        if (me < 256) {
          const int r = me >> 3;
          *reinterpret_cast<uint4*>(kr + r * kRope + (((me & 7) << 3) ^ m576_pf_swz(r))) = tile.rope;
        }
        const uint4 c = part_of(kb, me + 2 * kThreads);
        put_part(me + kThreads, b);
        const uint4 d = part_of(kb, me + 3 * kThreads);
        put_part(me + 2 * kThreads, c);
        put_part(me + 3 * kThreads, d);
      }
      __syncthreads();

      // 3. Scores of 32 queries in a warp, over 64 columns of the latents and 8 of the rotated parts.
      {
        const int me = here(), part = (me >> 5) & 7, from = part * 64, in_quad = (me & 3) | ((me & 16) >> 2);
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
          const int kb0 = b * 8, row = kb0 + in_quad, sw = m576_pf_swz(row);
          if (kb + kb0 >= of.k_end) break;
          const __half* const kp = ks + row * kLatent;
          float s[8] = {};
          uint4 k_now = m576_pf_lds_v4(kp + (from ^ sw));
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const uint4 q = i < kInRegs ? q_reg[i < kInRegs ? i : 0] : m576_pf_lds_v4(s_q + (i - kInRegs) * kThreads + me);
            const uint4 k_next = i < 7 ? m576_pf_lds_v4(kp + ((from + i * 8 + 8) ^ sw)) : m576_pf_lds_v4(kr + row * kRope + (from / 8 ^ sw));
            mla_mma_m8n8k4_rc(s, q.x, q.y, k_now.x, k_now.y);
            mla_mma_m8n8k4_rc(s, q.z, q.w, k_now.z, k_now.w);
            k_now = k_next;
          }
          mla_mma_m8n8k4_rc(s, qr_reg.x, qr_reg.y, k_now.x, k_now.y);
          mla_mma_m8n8k4_rc(s, qr_reg.z, qr_reg.w, k_now.z, k_now.w);
          const int it = here(), c0 = kb0 + (it & 2);
          const int he = (it >> 8) * 32 + ((it >> 2) & 3) * 8 + ((it & 16) >> 2) + (it & 1), ho = he + 2;
          const int se = m576_pf_qk_swz(he), so = m576_pf_qk_swz(ho);
          float* const to = s_qk + ((it >> 5) & 3) * kQueries * kKeys;
          float2* const at[4] = {reinterpret_cast<float2*>(to + he * kKeys + (c0 ^ se)), reinterpret_cast<float2*>(to + ho * kKeys + (c0 ^ so)),
                                 reinterpret_cast<float2*>(to + he * kKeys + ((c0 + 4) ^ se)), reinterpret_cast<float2*>(to + ho * kKeys + ((c0 + 4) ^ so))};
          if (part < 4) {
#pragma unroll
            for (int i = 0; i < 4; ++i) *at[i] = make_float2(s[2 * i], s[2 * i + 1]);
          }
          __syncthreads();
          if (part >= 4) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 v = *at[i];
              *at[i] = make_float2(v.x + s[2 * i], v.y + s[2 * i + 1]);
            }
          }
        }
      }
      if (threadIdx.x == 0) any_rescale = 0u;
      __syncthreads();

      // 4. The softmax as it goes, four queries in a warp. A token does not read what comes after it or lies
      // before its window, and those of another request nothing.
      const int me = here();
      const int k2 = (me & 15) << 1;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int h = (me >> 5) * 4 + pass * 2 + ((me & 31) >> 4), t = h >> 4;
        const int32_t mine = of.pos + (t - of.g), k = kb + k2;
        const bool of_request = t >= of.g && t < of.end;
        const bool live0 = of_request && k2 < count && k <= mine && k + p.window > mine;
        const bool live1 = of_request && k2 + 1 < count && k + 1 <= mine && k + 1 + p.window > mine;
        const int off = h * kKeys + (k2 ^ m576_pf_qk_swz(h));
        float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 v = *reinterpret_cast<const float2*>(s_qk + i * kQueries * kKeys + off);
          sum.x += v.x;
          sum.y += v.y;
        }
        const float v0 = live0 ? sum.x * (p.scale * kLog2E) : -INFINITY, v1 = live1 ? sum.y * (p.scale * kLog2E) : -INFINITY;
        float top = fmaxf(v0, v1);
#pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, sh));
        const float m_old = run_m[h], l_old = run_l[h];
        const float m_new = l_old > 0.0f ? fmaxf(m_old, top) : top;
        const float e0 = live0 ? m576_pf_ex2(v0 - m_new) : 0.0f, e1 = live1 ? m576_pf_ex2(v1 - m_new) : 0.0f;
        *reinterpret_cast<half2*>(ps + h * kWeights + k2) = __floats2half2_rn(e0, e1);
        float all = e0 + e1;
#pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) all += __shfl_xor_sync(0xFFFFFFFFu, all, sh);
        if ((me & 15) == 0) {
          const bool higher = l_old > 0.0f && m_new > m_old;
          const float a = higher ? m576_pf_ex2(m_old - m_new) : 1.0f;
          if (higher) any_rescale = 1u;
          alpha[h] = a;
          if (all > 0.0f) {
            run_l[h] = l_old * a + all;
            run_m[h] = m_new;
          }
        }
      }
      __syncthreads();

      // 5. The next rows are on their way while the values are summed.
      const int at_thread = here(), even = ((at_thread & 16) >> 2) + (at_thread & 1);
      tile = fetch(kb + kKeys);
      if (any_rescale) {
#pragma unroll
        for (int hm = 0; hm < 4; ++hm) {
          const float ae = alpha[(at_thread >> 8) * 32 + hm * 8 + even], ao = alpha[(at_thread >> 8) * 32 + hm * 8 + even + 2];
#pragma unroll
          for (int dn = 0; dn < 2; ++dn) {
            o[hm][dn][0] *= ae; o[hm][dn][1] *= ae; o[hm][dn][4] *= ae; o[hm][dn][5] *= ae;
            o[hm][dn][2] *= ao; o[hm][dn][3] *= ao; o[hm][dn][6] *= ao; o[hm][dn][7] *= ao;
          }
        }
      }
      const int col = ((at_thread >> 5) & 7) * 64 + ((at_thread >> 2) & 3) * 8 + ((at_thread & 16) >> 2);
#pragma unroll 1
      for (int k = 0; k < count; k += 4) {
        const int row = k + (at_thread & 3), at = col ^ m576_pf_swz(row);
        const uint2 v0 = m576_pf_lds_v2(ks + row * kLatent + at), v1 = m576_pf_lds_v2(ks + row * kLatent + (at ^ 32));
#pragma unroll
        for (int hm = 0; hm < 4; ++hm) {
          const uint2 w = m576_pf_lds_v2(ps + ((at_thread >> 8) * 32 + hm * 8 + ((at_thread & 3) | ((at_thread & 16) >> 2))) * kWeights + k);
          mla_mma_m8n8k4_rr(o[hm][0], w.x, w.y, v0.x, v0.y);
          mla_mma_m8n8k4_rr(o[hm][1], w.x, w.y, v1.x, v1.y);
        }
      }
      __syncthreads();
    }
    __syncthreads();
  }

  // 6. The sums over all weights, the sink's among them, which has a value of zero.
  const int me = here();
  if (me < kQueries) {
    const float l = run_l[me];
    const float none = p.sink != nullptr ? m576_pf_ex2(__ldg(p.sink + (me & 15)) * kLog2E - run_m[me]) : 0.0f;
    alpha[me] = l > 0.0f ? __frcp_rn(l + none) : 0.0f;
  }
  __syncthreads();
  const int col = ((me >> 5) & 7) * 64 + ((me >> 2) & 3) * 8 + (me & 2), even = ((me & 16) >> 2) + (me & 1);
#pragma unroll
  for (int hp = 0; hp < 2; ++hp) {
    if ((me >> 8) == hp) {
#pragma unroll
      for (int hm = 0; hm < 4; ++hm) {
        const int he = hm * 8 + even, ho = hm * 8 + even + 2, se = (he & 7) << 3, so = (ho & 7) << 3;
        const float ie = alpha[hp * 32 + he], io = alpha[hp * 32 + ho];
#pragma unroll
        for (int dn = 0; dn < 2; ++dn) {
          const int c = col + dn * 32;
          __half *e = ks + he * kLatent, *f = ks + ho * kLatent;
          *reinterpret_cast<half2*>(e + (c ^ se)) = __floats2half2_rn(o[hm][dn][0] * ie, o[hm][dn][1] * ie);
          *reinterpret_cast<half2*>(e + ((c + 4) ^ se)) = __floats2half2_rn(o[hm][dn][4] * ie, o[hm][dn][5] * ie);
          *reinterpret_cast<half2*>(f + (c ^ so)) = __floats2half2_rn(o[hm][dn][2] * io, o[hm][dn][3] * io);
          *reinterpret_cast<half2*>(f + ((c + 4) ^ so)) = __floats2half2_rn(o[hm][dn][6] * io, o[hm][dn][7] * io);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = me + u * kThreads, r = i >> 6, c = (i & 63) << 3;
      if (hp * 32 + r < tokens * kHeads) {
        *reinterpret_cast<uint4*>(p.out + (static_cast<int64_t>(tok0) * kHeads + hp * 32 + r) * kLatent + c) =
            *reinterpret_cast<const uint4*>(ks + r * kLatent + (c ^ ((r & 7) << 3)));
      }
    }
    if (hp == 0) __syncthreads();
  }
}

// What this rank has of the rows before the pass, in FP16, and zeros for those of the others.
__global__ void latent576_earlier_kernel(OnecatMlaLatent576EarlierDesc p) {
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t place = static_cast<int32_t>(blockIdx.x), seq = static_cast<int32_t>(blockIdx.y);
  const int32_t first = __ldg(p.query_start_loc + seq);
  const int32_t pos = __ldg(p.positions + first) - p.window + place, row = __ldg(p.token_to_row + first);
  const int32_t vb = pos >= 0 && row >= 0 ? __ldg(p.block_table + static_cast<int64_t>(row) * p.max_blocks_per_seq + pos / p.block_size) : -1;
  const bool mine = vb >= 0 && vb != p.virtual_dummy_block && vb % p.dcp_size == p.dcp_rank;
  uint4* to = reinterpret_cast<uint4*>(static_cast<__half*>(p.out_fp16) + (static_cast<int64_t>(seq) * p.window + place) * kRow);
  if (!mine) {
    if (tid < 72) to[tid] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const int64_t at = static_cast<int64_t>(vb / p.dcp_size) * p.block_size + pos % p.block_size;
  if (tid < 64) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(p.c_kv_cache_i8) + at * kLatent) + tid);
    to[tid] = dequant_i8x8_to_h2x4(raw, __ldg(p.c_kv_scales_fp32 + at * 8 + (tid >> 3)));
  } else if (tid < 72) {
    to[tid] = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(p.k_rope_cache_fp16) + at * kRope) + (tid - 64));
  }
}

OnecatStatus invalid(const char* what) {
  onecat::detail::set_last_error("%s: invalid args", what);
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace

extern "C" OnecatStatus onecat_attn_mla_latent576_window(const OnecatMlaLatent576WindowDesc* d, OnecatStream stream) {
  const char* what = "onecat_attn_mla_latent576_window";
  if (d != nullptr && d->num_tokens == 0) return ONECAT_OK;
  if (d == nullptr || d->num_tokens < 0 || d->window <= 0 || d->q_fp16 == nullptr || d->rows_fp16 == nullptr || d->earlier_fp16 == nullptr ||
      d->out_fp16 == nullptr || d->token_to_seq == nullptr || d->query_start_loc == nullptr || d->positions == nullptr) {
    return invalid(what);
  }
  if (d->num_q_heads != kHeads) {
    onecat::detail::set_last_error("%s: for 16 heads", what);
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int device = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev(device);
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  static std::atomic<uint32_t> ready{0u};
  mla_ensure_max_smem(latent576_window_kernel, ready, (device >= 0 && device < 32) ? (1u << device) : 0u, kSmem);
  const WindowArgs args{static_cast<const __half*>(d->q_fp16), static_cast<const __half*>(d->rows_fp16), static_cast<const __half*>(d->earlier_fp16),
                        d->attn_sink_fp32, static_cast<__half*>(d->out_fp16), d->token_to_seq, d->query_start_loc, d->positions,
                        d->num_tokens, d->window, d->softmax_scale};
  latent576_window_kernel<<<(d->num_tokens + kTokens - 1) / kTokens, kThreads, kSmem, onecat::detail::unwrap_stream(stream)>>>(args);
  return onecat::detail::check_cuda(cudaGetLastError(), what);
}

extern "C" OnecatStatus onecat_attn_mla_latent576_earlier_rows(const OnecatMlaLatent576EarlierDesc* d, OnecatStream stream) {
  const char* what = "onecat_attn_mla_latent576_earlier_rows";
  if (d != nullptr && d->num_seqs == 0) return ONECAT_OK;
  if (d == nullptr || d->num_seqs < 0 || d->window <= 0 || d->window > 65535 || d->block_size <= 0 || d->max_blocks_per_seq <= 0 || d->dcp_size <= 0 ||
      d->dcp_rank < 0 || d->dcp_rank >= d->dcp_size || d->c_kv_cache_i8 == nullptr || d->c_kv_scales_fp32 == nullptr || d->k_rope_cache_fp16 == nullptr ||
      d->block_table == nullptr || d->token_to_row == nullptr || d->query_start_loc == nullptr || d->positions == nullptr || d->out_fp16 == nullptr) {
    return invalid(what);
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  latent576_earlier_kernel<<<dim3(d->window, d->num_seqs), 96, 0, onecat::detail::unwrap_stream(stream)>>>(*d);
  return onecat::detail::check_cuda(cudaGetLastError(), what);
}
