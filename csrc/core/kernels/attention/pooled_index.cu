// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Attention: an index that keeps one key for a pool of tokens.
//
// A token's key is normed and kept as it is in the token's block. When the last token of a pool is
// there, the members' keys give the pool's key: two projections of each, one of them the gate that
// weighs the members channel by channel, then a norm and the rotation of the pool's first position.
// A query scores the pools of its sequence that lie before its own; the best ones and its own pool
// become the list of tokens that the sparse attention reads.
// Zero Torch / Python / getenv. lmem == 0B.

#include "kernels/attention/mla_indexer_topk_common.cuh"
#include "kernels/common/core_common.cuh"
#include "onecat/ops_attention_mla.h"

#include <cmath>
#include <cstdint>

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::warp_reduce_max;
using onecat::sm70::warp_reduce_sum;

constexpr int kDim = 128;     // Numbers of a key.
constexpr int kGroup = 64;    // Numbers that share a scale; the second group is the rotated one.
constexpr int kMostPool = 8;  // Tokens of a pool.
constexpr int kMostHeads = 32;
constexpr int kMostPicks = 512;

__host__ __device__ __forceinline__ int32_t pool_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) ++s;
  return s;
}

struct PoolCache {
  const int32_t* block_table;
  const int32_t* token_to_seq;
  const int32_t* positions;
  int32_t max_blocks_per_seq;
  int32_t block_size;
  int32_t dcp_mask;
  int32_t dcp_shift;
  int32_t dcp_rank;
  int32_t virtual_dummy_block;
  int32_t phys_dummy_block;
};

// This rank's place of block `vb`, -1 if another rank has it.
__device__ __forceinline__ int32_t pool_local_block(const PoolCache& c, int32_t vb) {
  if (vb < 0) return -1;
  if (c.virtual_dummy_block > 0 && vb == c.virtual_dummy_block) return c.phys_dummy_block;
  return (vb & c.dcp_mask) == c.dcp_rank ? vb >> c.dcp_shift : -1;
}

// Row of token `tok` in this rank's caches, -1 if it has none here.
__device__ __forceinline__ int64_t pool_token_row(const PoolCache& c, int32_t tok, int32_t pos) {
  const int32_t seq = __ldg(c.token_to_seq + tok);
  if (seq < 0 || pos < 0) return -1;
  const int32_t lb = pos / c.block_size;
  if (lb >= c.max_blocks_per_seq) return -1;
  const int32_t pb = pool_local_block(
      c, __ldg(c.block_table + static_cast<int64_t>(seq) * c.max_blocks_per_seq + lb));
  return pb < 0 ? -1 : static_cast<int64_t>(pb) * c.block_size + (pos - lb * c.block_size);
}

// 1. A token's key, normed, into its row.
__global__ __launch_bounds__(64, 16) void pooled_index_token_keys_kernel(
    PoolCache c, const __half* __restrict__ k_raw, const __half* __restrict__ norm_w,
    __half* __restrict__ token_keys, float eps) {
  __shared__ float s_sum[2];
  const int32_t tok = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
  const int64_t row = pool_token_row(c, tok, __ldg(c.positions + tok));
  if (row < 0) return;
  const float2 x = __half22float2(
      __ldg(reinterpret_cast<const half2*>(k_raw + static_cast<int64_t>(tok) * kDim) + tid));
  const float sq = block_reduce_sum<2>(fmaf(x.x, x.x, x.y * x.y), s_sum);
  const float inv = rsqrtf(sq * (1.0f / kDim) + eps);
  const float2 w = __half22float2(__ldg(reinterpret_cast<const half2*>(norm_w) + tid));
  reinterpret_cast<half2*>(token_keys + row * kDim)[tid] =
      __floats2half2_rn(x.x * inv * w.x, x.y * inv * w.y);
}

// 2. The key of a pool whose last member is token `tok`. A thread has one channel of it.
__global__ __launch_bounds__(128, 8) void pooled_index_pool_keys_kernel(
    PoolCache c, const __half* __restrict__ value_w, const __half* __restrict__ gate_w,
    const __half* __restrict__ member_bias, const __half* __restrict__ norm_w,
    const float* __restrict__ cos_sin, const __half* __restrict__ token_keys,
    int8_t* __restrict__ pool_keys, float* __restrict__ pool_scales,
    const int32_t* __restrict__ first_rows, int32_t pool, int32_t max_position, float eps) {
  __shared__ __align__(16) float s_key[kMostPool][kDim];
  __shared__ float s_out[kDim];
  __shared__ float s_sum[4];
  const int32_t tok = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const int32_t pos = __ldg(c.positions + tok);
  if (pos < 0 || (pos + 1) % pool != 0) return;
  const int64_t last = pool_token_row(c, tok, pos);
  if (last < 0) return;
  const int64_t first = last - (pool - 1);
  for (int32_t m = 0; m < pool; ++m) {
    s_key[m][tid] = __half2float(token_keys[(first + m) * kDim + tid]);
  }
  __syncthreads();

  // The member's two projections in this channel; the gate's softmax runs over the members.
  float most = -INFINITY, all = 0.0f, sum = 0.0f;
  const __half* vw = value_w + tid * kDim;
  const __half* gw = gate_w + tid * kDim;
  for (int32_t m = 0; m < pool; ++m) {
    float v = 0.0f, g = 0.0f;
    for (int32_t k = 0; k < kDim; k += 4) {
      const uint2 vb = __ldg(reinterpret_cast<const uint2*>(vw + k));
      const uint2 gb = __ldg(reinterpret_cast<const uint2*>(gw + k));
      const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vb.x));
      const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vb.y));
      const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gb.x));
      const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gb.y));
      const float4 x = *reinterpret_cast<const float4*>(&s_key[m][k]);
      v = fmaf(v0.x, x.x, fmaf(v0.y, x.y, fmaf(v1.x, x.z, fmaf(v1.y, x.w, v))));
      g = fmaf(g0.x, x.x, fmaf(g0.y, x.y, fmaf(g1.x, x.z, fmaf(g1.y, x.w, g))));
    }
    g += __half2float(__ldg(member_bias + m * kDim + tid));
    // Running softmax: what is summed so far is rescaled when a larger gate comes.
    if (g > most) {
      const float down = expf(most - g);
      all = fmaf(all, down, 1.0f);
      sum = fmaf(sum, down, v);
      most = g;
    } else {
      const float w = expf(g - most);
      all += w;
      sum = fmaf(w, v, sum);
    }
  }
  const float x = sum / all;
  const float inv = rsqrtf(block_reduce_sum<4>(x * x, s_sum) * (1.0f / kDim) + eps);
  s_out[tid] = x * inv * __half2float(__ldg(norm_w + tid));
  __syncthreads();

  float y = s_out[tid];
  if (tid >= kGroup) {  // Pairs of neighbours turn by the position of the pool's first member.
    const int32_t pair = (tid - kGroup) >> 1, other = tid ^ 1;
    const int32_t row = first_rows != nullptr ? __ldg(first_rows + tok) : pos - (pool - 1);
    const int32_t at = min(max(row, 0), max_position - 1);
    const float* cs = cos_sin + static_cast<int64_t>(at) * kGroup;
    const float co = __ldg(cs + pair), si = __ldg(cs + 32 + pair);
    y = (tid & 1) != 0 ? fmaf(y, co, s_out[other] * si) : fmaf(y, co, -s_out[other] * si);
  }
  const float2 pairmax = make_float2(fabsf(y), 0.0f);
  float amax = warp_reduce_max(pairmax.x);
  if (lane == 0) s_sum[warp] = amax;
  __syncthreads();
  amax = fmaxf(s_sum[warp & ~1], s_sum[warp | 1]);
  const float scale = amax > 1e-8f ? amax * (1.0f / 127.0f) : 1.0f;
  const float back = amax > 1e-8f ? 127.0f / amax : 0.0f;
  const int64_t row = first / pool;
  pool_keys[row * kDim + tid] =
      static_cast<int8_t>(max(-127, min(127, __float2int_rn(y * back))));
  if ((tid & (kGroup - 1)) == 0) pool_scales[row * 2 + (tid >> 6)] = scale;
}

// 3. The blocks of each sequence that this rank has, in order.
__global__ __launch_bounds__(256) void pooled_index_owned_kernel(
    PoolCache c, const int32_t* __restrict__ seq_lens, int32_t* __restrict__ owned_lb,
    int32_t* __restrict__ owned_counts, int32_t max_owned_blocks) {
  __shared__ uint32_t s_warp[8], s_total;
  const int32_t seq = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t blocks = min((max(__ldg(seq_lens + seq), 0) + c.block_size - 1) / c.block_size,
                             c.max_blocks_per_seq);
  const int32_t* table = c.block_table + static_cast<int64_t>(seq) * c.max_blocks_per_seq;
  int32_t* out = owned_lb + static_cast<int64_t>(seq) * max_owned_blocks;
  uint32_t written = 0;
  for (int32_t base = 0; base < blocks; base += 256) {
    const int32_t lb = base + tid;
    const bool mine = lb < blocks && pool_local_block(c, __ldg(table + lb)) >= 0;
    const uint32_t at = written + onecat::sm70::mla_topk_detail::idx_cta_scan_u32<256>(
                                      mine ? 1u : 0u, tid >> 5, tid & 31, s_warp, &s_total);
    if (mine && at < static_cast<uint32_t>(max_owned_blocks)) out[at] = lb;
    written += s_total;
    __syncthreads();
  }
  if (tid == 0) {
    owned_counts[seq] = min(static_cast<int32_t>(written), max_owned_blocks);
  }
}

// 4. Scores of a query against this rank's pools before its own: the sum over the heads of the
// head's weight times the positive part of query times key. Grid: [parts of the pools, rows]. A
// warp takes one pool; two lanes take a head, one for each half of the key.
__global__ __launch_bounds__(256, 4) void pooled_index_score_kernel(
    PoolCache c, const __half* __restrict__ q, const __half* __restrict__ weights,
    const float* __restrict__ cos_sin, const int8_t* __restrict__ pool_keys,
    const float* __restrict__ pool_scales, const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts, __half* __restrict__ out_scores,
    int32_t* __restrict__ out_last_visible, int32_t heads, int32_t pool, int32_t max_position,
    int32_t max_owned_blocks, int32_t score_stride, float weight_scale) {
  __shared__ __align__(16) float s_q[kMostHeads][kDim];
  __shared__ float s_w[kMostHeads];
  const int32_t row = static_cast<int32_t>(blockIdx.y), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const int32_t pos = __ldg(c.positions + row), seq = __ldg(c.token_to_seq + row);
  const int32_t own = pos < 0 || seq < 0 ? 0 : pos / pool;  // Pools before the query's.
  if (blockIdx.x == 0 && tid == 0) out_last_visible[row] = own * pool - 1;
  if (own == 0) return;

  const float* cs = cos_sin + static_cast<int64_t>(min(pos, max_position - 1)) * kGroup;
  for (int32_t i = tid; i < heads * (kDim / 2); i += 256) {
    const int32_t h = i / (kDim / 2), d = (i % (kDim / 2)) * 2;
    const float2 x = __half22float2(__ldg(reinterpret_cast<const half2*>(
        q + (static_cast<int64_t>(row) * heads + h) * kDim + d)));
    float a = x.x, b = x.y;
    if (d >= kGroup) {
      const int32_t pair = (d - kGroup) >> 1;
      const float co = __ldg(cs + pair), si = __ldg(cs + 32 + pair);
      a = fmaf(x.x, co, -x.y * si);
      b = fmaf(x.y, co, x.x * si);
    }
    s_q[h][d] = a;
    s_q[h][d + 1] = b;
  }
  if (tid < heads) {
    s_w[tid] = __half2float(__ldg(weights + static_cast<int64_t>(row) * heads + tid)) *
               weight_scale;
  }
  __syncthreads();

  const int32_t per_block = c.block_size / pool;
  const int32_t* olb = owned_lb + static_cast<int64_t>(seq) * max_owned_blocks;
  const int32_t* table = c.block_table + static_cast<int64_t>(seq) * c.max_blocks_per_seq;
  const int32_t cols = min(__ldg(owned_counts + seq) * per_block, score_stride);
  __half* out = out_scores + static_cast<int64_t>(row) * score_stride;
  const int32_t step = static_cast<int32_t>(gridDim.x) * 8;
  for (int32_t col = static_cast<int32_t>(blockIdx.x) * 8 + warp; col < cols; col += step) {
    const int32_t ob = col / per_block, in = col - ob * per_block, lb = __ldg(olb + ob);
    if (lb * per_block + in >= own) break;  // The list is in order: later ones are not visible.
    const int32_t pb = pool_local_block(c, __ldg(table + lb));
    float score = 0.0f;
    if (pb >= 0) {
      const int64_t at = static_cast<int64_t>(pb) * per_block + in;
      const int32_t* key = reinterpret_cast<const int32_t*>(pool_keys + at * kDim);
      const float2 scale = __ldg(reinterpret_cast<const float2*>(pool_scales) + at);
      for (int32_t base = 0; base < heads; base += 16) {
        const int32_t h = base + (lane >> 1), half_at = (lane & 1) * (kGroup / 4);
        float dot = 0.0f;
        if (h < heads) {
          for (int32_t i = 0; i < kGroup / 4; ++i) {
            const int32_t b = __ldg(key + half_at + i);
            const float4 x = reinterpret_cast<const float4*>(s_q[h])[half_at + i];
            dot = fmaf(x.x, static_cast<float>((b << 24) >> 24),
                       fmaf(x.y, static_cast<float>((b << 16) >> 24),
                            fmaf(x.z, static_cast<float>((b << 8) >> 24),
                                 fmaf(x.w, static_cast<float>(b >> 24), dot))));
          }
          dot *= (lane & 1) != 0 ? scale.y : scale.x;
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        const bool counts = (lane & 1) == 0 && h < heads;
        score += warp_reduce_sum(counts && dot > 0.0f ? dot * s_w[h] : 0.0f);
      }
    }
    if (lane == 0) out[col] = __float2half_rn(score);
  }
}

// The queries of a row as the scorer for long passes takes them. A thread has a pair of neighbours. A row
// with at most `picks` pools before its own reads them all: it has none for the scorer to look at.
__global__ __launch_bounds__(256) void pooled_index_queries_kernel(
    __half* __restrict__ q, const __half* __restrict__ weights, float* __restrict__ out_weights,
    int32_t* __restrict__ out_last_visible, const float* __restrict__ cos_sin,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ rope_rows, int32_t heads,
    int32_t pool, int32_t max_position, float weight_scale, int32_t picks) {
  const int32_t row = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t pos = __ldg(positions + row);
  if (tid == 0) out_last_visible[row] = pos / pool <= picks ? -1 : pos / pool * pool - 1;
  if (tid < heads) {
    const int64_t at = static_cast<int64_t>(row) * heads + tid;
    out_weights[at] = __half2float(__ldg(weights + at)) * weight_scale;
  }
  const int32_t turn = __ldg(rope_rows + row);
  const float* cs = cos_sin + static_cast<int64_t>(min(max(turn, 0), max_position - 1)) * kGroup;
  for (int32_t i = tid; i < heads * (kGroup / 2); i += 256) {
    const int32_t h = i / (kGroup / 2), pair = i % (kGroup / 2);
    half2* at = reinterpret_cast<half2*>(
        q + (static_cast<int64_t>(row) * heads + h) * kDim + kGroup) + pair;
    const float2 x = __half22float2(*at);
    const float co = __ldg(cs + pair), si = __ldg(cs + 32 + pair);
    *at = __floats2half2_rn(fmaf(x.x, co, -x.y * si), fmaf(x.y, co, x.x * si));
  }
}

// 5. The tokens of the best `picks` pools of all ranks and of the query's own pool, in order. Grid:
// a block a row; `pairs` holds each rank's best ones (key of the score << 32 | pool), 0 for none.
__global__ __launch_bounds__(256, 4) void pooled_index_select_kernel(
    const uint64_t* __restrict__ pairs, const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_tokens, int32_t rows, int32_t shards, int32_t per_shard,
    int32_t picks, int32_t pool, int32_t topk) {
  __shared__ int32_t s_ids[kMostPicks];
  __shared__ uint32_t s_bins[256], s_warp[8], s_total;
  const int32_t row = static_cast<int32_t>(blockIdx.x), tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  const int32_t pos = __ldg(positions + row), n = shards * per_shard;
  int32_t* out = out_tokens + static_cast<int64_t>(row) * topk;
  if (pos / pool <= picks) {  // All of them, whether or not they were looked at.
    for (int32_t i = tid; i < topk; i += 256) out[i] = i <= pos ? i : -1;
    return;
  }
  const auto pair = [&](int32_t i) {
    const int32_t s = i / per_shard;
    return __ldg(reinterpret_cast<const uint2*>(pairs) +
                 (static_cast<int64_t>(s) * rows + row) * per_shard + (i - s * per_shard));
  };
  // The bin in which the count from the top reaches `want`, 0 if it never does; `*above`: in the bins
  // over it.
  const auto bin_of = [&](uint32_t want, uint32_t* above) {
    uint32_t mine = s_bins[255 - tid];  // From the top down.
    const uint32_t before = onecat::sm70::mla_topk_detail::idx_cta_scan_u32<256>(
        mine, warp, lane, s_warp, &s_total);
    const bool here = before < want && before + mine >= want;
    if (here) s_ids[0] = 255 - tid, s_ids[1] = static_cast<int32_t>(before);
    __syncthreads();
    const bool found = s_total >= want;
    *above = found ? static_cast<uint32_t>(s_ids[1]) : s_total;
    return found ? static_cast<uint32_t>(s_ids[0]) : 0u;
  };

  // The key that the last pick has, a byte at a time.
  uint32_t cut = 0, over = 0;
  for (int pass = 0; pass < 2; ++pass) {
    s_bins[tid] = 0u;
    __syncthreads();
    for (int32_t i = tid; i < n; i += 256) {
      const uint32_t key = pair(i).y;
      if (key == 0u) continue;
      if (pass == 0) atomicAdd(&s_bins[key >> 8], 1u);
      else if ((key >> 8) == cut) atomicAdd(&s_bins[key & 255u], 1u);
    }
    __syncthreads();
    uint32_t above = 0;
    const uint32_t bin = bin_of(static_cast<uint32_t>(picks) - over, &above);
    over += above;
    cut = pass == 0 ? bin : (cut << 8) | bin;
    __syncthreads();
  }
  cut = max(cut, 1u);
  // Those above the cut, then those at it until there are enough. Their order is made afterwards.
  uint32_t written = 0;
  for (int pass = 0; pass < 2; ++pass) {
    uint32_t mine = 0;
    for (int32_t i = tid; i < n; i += 256) {
      const uint32_t key = pair(i).y;
      mine += (pass == 0 ? key > cut : key == cut) ? 1u : 0u;
    }
    uint32_t at = written + onecat::sm70::mla_topk_detail::idx_cta_scan_u32<256>(
                                mine, warp, lane, s_warp, &s_total);
    for (int32_t i = tid; i < n && mine > 0; i += 256) {
      const uint2 p = pair(i);
      if (!(pass == 0 ? p.y > cut : p.y == cut)) continue;
      if (at < static_cast<uint32_t>(picks)) s_ids[at] = static_cast<int32_t>(p.x);
      ++at;
    }
    written += s_total;
    __syncthreads();
  }
  const int32_t found = min(static_cast<int32_t>(written), picks);
  const int32_t own = pos < 0 ? 0 : pos / pool;
  for (int32_t i = tid; i < kMostPicks; i += 256) {
    if (i >= found) s_ids[i] = 0x7FFFFFFF;
  }
  __syncthreads();
  for (int32_t k = 2; k <= kMostPicks; k <<= 1) {  // Bitonic, ascending; 256 comparators.
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      const int32_t lo = ((tid / j) * j * 2) + tid % j, hi = lo + j;
      const int32_t a = s_ids[lo], b = s_ids[hi];
      if ((a > b) == ((lo & k) == 0)) {
        s_ids[lo] = b;
        s_ids[hi] = a;
      }
      __syncthreads();
    }
  }
  for (int32_t i = tid; i < topk; i += 256) {
    const int32_t p = i / pool, in = i - p * pool;
    int32_t token = -1;
    if (pos >= 0 && p < found) {
      token = s_ids[p] * pool + in;
    } else if (pos >= 0 && p == found) {
      token = own * pool + in <= pos ? own * pool + in : -1;
    }
    out[i] = token;
  }
}

__global__ __launch_bounds__(256) void recent_positions_kernel(
    const int32_t* __restrict__ positions, int32_t* __restrict__ out_tokens, int32_t rows,
    int32_t window, int32_t topk) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= static_cast<int64_t>(rows) * topk) return;
  const int32_t row = static_cast<int32_t>(i / topk), at = static_cast<int32_t>(i - int64_t{row} * topk);
  const int32_t pos = __ldg(positions + row), first = max(0, pos - window + 1);
  out_tokens[i] = pos >= 0 && first + at <= pos ? first + at : -1;
}

__global__ __launch_bounds__(256) void draft_lists_kernel(
    const int32_t* __restrict__ picks, const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions, int32_t* __restrict__ out_tokens, int32_t rows,
    int32_t width, int32_t topk) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= static_cast<int64_t>(rows) * topk) return;
  const int32_t row = static_cast<int32_t>(i / topk), at = static_cast<int32_t>(i - int64_t{row} * topk);
  const int32_t seq = row / width, first = seq * width, own = at - (topk - width);
  if (own < 0) {
    out_tokens[i] = __ldg(picks + static_cast<int64_t>(__ldg(slots + seq)) * topk + at);
  } else {
    out_tokens[i] = own <= row - first ? __ldg(positions + first + own) : -1;
  }
}

template <typename Desc>
PoolCache cache_of(const Desc& d) {
  const int32_t dcp = d.dcp_size > 0 ? d.dcp_size : 1;
  return PoolCache{d.block_table,
                   d.token_to_seq,
                   d.positions,
                   d.max_blocks_per_seq,
                   d.block_size,
                   dcp - 1,
                   pool_shift(dcp),
                   d.dcp_rank,
                   d.virtual_dummy_block,
                   d.phys_dummy_block};
}

template <typename Desc>
bool cache_ok(const Desc& d) {
  const int32_t dcp = d.dcp_size > 0 ? d.dcp_size : 1;
  return d.block_table && d.token_to_seq && d.positions && d.cos_sin_cache &&
         d.max_blocks_per_seq > 0 && d.max_position > 0 && d.pool >= 2 && d.pool <= kMostPool &&
         d.block_size > 0 && d.block_size % d.pool == 0 && d.dim == kDim &&
         (dcp & (dcp - 1)) == 0 && d.dcp_rank >= 0 && d.dcp_rank < dcp;
}

OnecatStatus refuse(const char* what) {
  onecat::detail::set_last_error("%s: invalid args", what);
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_pooled_index_keys(const OnecatPooledIndexKeysDesc* desc,
                                           OnecatStream stream) {
  const char* what = "onecat_attn_pooled_index_keys";
  if (desc != nullptr && desc->num_tokens <= 0) return ONECAT_OK;
  if (desc == nullptr || !cache_ok(*desc) || !desc->k_raw_fp16 || !desc->k_norm_w_fp16 ||
      !desc->value_w_fp16 || !desc->gate_w_fp16 || !desc->member_bias_fp16 ||
      !desc->pool_norm_w_fp16 || !desc->token_keys_fp16 || !desc->pool_keys_i8 ||
      !desc->pool_scales_fp32) {
    return refuse(what);
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const PoolCache cache = cache_of(*desc);
  const auto rows = static_cast<unsigned int>(desc->num_tokens);
  auto* keys = static_cast<__half*>(desc->token_keys_fp16);
  pooled_index_token_keys_kernel<<<rows, 64, 0, cs>>>(
      cache, static_cast<const __half*>(desc->k_raw_fp16),
      static_cast<const __half*>(desc->k_norm_w_fp16), keys, desc->norm_eps);
  pooled_index_pool_keys_kernel<<<rows, 128, 0, cs>>>(
      cache, static_cast<const __half*>(desc->value_w_fp16),
      static_cast<const __half*>(desc->gate_w_fp16),
      static_cast<const __half*>(desc->member_bias_fp16),
      static_cast<const __half*>(desc->pool_norm_w_fp16), desc->cos_sin_cache, keys,
      desc->pool_keys_i8, desc->pool_scales_fp32, desc->first_rows, desc->pool, desc->max_position,
      desc->norm_eps);
  return check_kernel_launch(what);
}

OnecatStatus onecat_attn_pooled_index_score(const OnecatPooledIndexScoreDesc* desc,
                                            OnecatStream stream) {
  const char* what = "onecat_attn_pooled_index_score";
  if (desc != nullptr && desc->num_rows <= 0) return ONECAT_OK;
  if (desc == nullptr || !cache_ok(*desc) || !desc->q_fp16 || !desc->weights_fp16 ||
      !desc->pool_keys_i8 || !desc->pool_scales_fp32 || !desc->owned_lb || !desc->owned_counts ||
      !desc->out_scores_fp16 || !desc->out_last_visible || desc->heads <= 0 ||
      desc->heads > kMostHeads || desc->max_owned_blocks <= 0 || desc->score_stride <= 0 ||
      (desc->reuse_owned == 0 && (!desc->seq_lens || desc->num_seqs <= 0))) {
    return refuse(what);
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const PoolCache cache = cache_of(*desc);
  if (desc->reuse_owned == 0) {
    pooled_index_owned_kernel<<<static_cast<unsigned int>(desc->num_seqs), 256, 0, cs>>>(
        cache, desc->seq_lens, desc->owned_lb, desc->owned_counts, desc->max_owned_blocks);
  }
  // Few rows share out the pools among the blocks that fit at once.
  const int32_t parts = std::max(1, std::min(160 / desc->num_rows, desc->score_stride / 64 + 1));
  const dim3 grid(static_cast<unsigned int>(parts), static_cast<unsigned int>(desc->num_rows));
  pooled_index_score_kernel<<<grid, 256, 0, cs>>>(
      cache, static_cast<const __half*>(desc->q_fp16),
      static_cast<const __half*>(desc->weights_fp16), desc->cos_sin_cache, desc->pool_keys_i8,
      desc->pool_scales_fp32, desc->owned_lb, desc->owned_counts,
      static_cast<__half*>(desc->out_scores_fp16), desc->out_last_visible, desc->heads, desc->pool,
      desc->max_position, desc->max_owned_blocks, desc->score_stride, desc->weight_scale);
  return check_kernel_launch(what);
}

OnecatStatus onecat_attn_pooled_index_queries(void* q_inout_fp16, const void* weights_fp16,
                                              float* out_weights_fp32, int32_t* out_last_visible,
                                              const float* cos_sin_cache, const int32_t* positions,
                                              const int32_t* rope_rows, int32_t num_rows,
                                              int32_t heads, int32_t pool,
                                              int32_t max_position, float weight_scale,
                                              int32_t picks, OnecatStream stream) {
  const char* what = "onecat_attn_pooled_index_queries";
  if (num_rows <= 0) return ONECAT_OK;
  if (!q_inout_fp16 || !weights_fp16 || !out_weights_fp32 || !out_last_visible ||
      !cos_sin_cache || !positions || heads <= 0 || heads > 256 || pool <= 0 ||
      max_position <= 0) {
    return refuse(what);
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  pooled_index_queries_kernel<<<static_cast<unsigned int>(num_rows), 256, 0,
                                onecat::detail::unwrap_stream(stream)>>>(
      static_cast<__half*>(q_inout_fp16), static_cast<const __half*>(weights_fp16),
      out_weights_fp32, out_last_visible, cos_sin_cache, positions,
      rope_rows != nullptr ? rope_rows : positions, heads, pool, max_position, weight_scale, picks);
  return check_kernel_launch(what);
}

OnecatStatus onecat_attn_pooled_index_select(const uint64_t* pairs, const int32_t* positions,
                                             int32_t* out_tokens, int32_t num_rows, int32_t shards,
                                             int32_t per_shard, int32_t pool, int32_t topk,
                                             OnecatStream stream) {
  const char* what = "onecat_attn_pooled_index_select";
  if (num_rows <= 0) return ONECAT_OK;
  const int32_t picks = pool > 0 ? topk / pool - 1 : 0;
  if (!pairs || !positions || !out_tokens || shards <= 0 || per_shard <= 0 || pool < 2 ||
      topk % pool != 0 || picks < 1 || picks >= kMostPicks) {
    return refuse(what);
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  pooled_index_select_kernel<<<static_cast<unsigned int>(num_rows), 256, 0,
                               onecat::detail::unwrap_stream(stream)>>>(
      pairs, positions, out_tokens, num_rows, shards, per_shard, picks, pool, topk);
  return check_kernel_launch(what);
}

OnecatStatus onecat_attn_recent_positions(const int32_t* positions, int32_t* out_tokens,
                                          int32_t num_rows, int32_t window, int32_t topk,
                                          OnecatStream stream) {
  const char* what = "onecat_attn_recent_positions";
  if (num_rows <= 0) return ONECAT_OK;
  if (!positions || !out_tokens || window <= 0 || topk < window) return refuse(what);
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const auto blocks = static_cast<unsigned int>((int64_t{num_rows} * topk + 255) / 256);
  recent_positions_kernel<<<blocks, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
      positions, out_tokens, num_rows, window, topk);
  return check_kernel_launch(what);
}

OnecatStatus onecat_attn_draft_lists(const int32_t* picks, const int32_t* slots,
                                     const int32_t* positions, int32_t* out_tokens,
                                     int32_t num_seqs, int32_t width, int32_t topk,
                                     OnecatStream stream) {
  const char* what = "onecat_attn_draft_lists";
  if (num_seqs <= 0) return ONECAT_OK;
  if (!picks || !slots || !positions || !out_tokens || width <= 0 || topk <= width) return refuse(what);
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, what);
  const int32_t rows = num_seqs * width;
  const auto blocks = static_cast<unsigned int>((int64_t{rows} * topk + 255) / 256);
  draft_lists_kernel<<<blocks, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
      picks, slots, positions, out_tokens, rows, width, topk);
  return check_kernel_launch(what);
}

}  // extern "C"
