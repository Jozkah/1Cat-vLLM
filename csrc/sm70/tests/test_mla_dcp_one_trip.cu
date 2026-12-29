// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_attn_mla_dcp_latent576_ll_fused with 8 and 16 heads on each of four ranks against the four launches
// it stands for: exchange of the queries, reading, exchange of the partial sums, their combination. With
// --bench, times of both. Then onecat_attn_mla_latent576_one_trip, which also turns the queries and stores
// the rows of the tokens, against onecat_attn_mla_latent576_prep_fp16 before it. And a long pass of 8 heads whose
// kernel reads and writes the peers' memory, onecat_attn_mla_dcp_latent576_p2p, against the launches. Exit 77 with fewer than four GPUs that NVLink joins.
#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

constexpr int W = 4, kBlock = 16, kTopk = 2048, kContext = 6000, kBlocks = kContext / kBlock + 4, kMostRows = 512, kMostHeads = 16;
constexpr size_t kWork = size_t{256} << 20;
#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)

struct Rank {
  OnecatSession sess;
  OnecatStream st;
  cudaStream_t cs;
  OnecatComm comm;
  half *q, *q_all, *rope, *out[2];
  int8_t* kv;
  float *scales, *sink;
  int32_t *table, *t2s, *starts, *positions, *picks;
  char *partial, *received;
  half *raw, *norm;
  float *turns, *back;  // `back`: the same table from its end, read through `back_rows`
  int32_t* back_rows;
  void* work;
  size_t cached;
};
Rank g[W];

template <class T> T* room(size_t n) { T* p; OK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> void fill(const Rank& r, T* p, const std::vector<T>& v) { OK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, r.cs)); OK(cudaStreamSynchronize(r.cs)); }
template <class T> std::vector<T> down(const Rank& r, const T* p, size_t n) { std::vector<T> v(n); OK(cudaMemcpyAsync(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, r.cs)); OK(cudaStreamSynchronize(r.cs)); return v; }
std::vector<half> halves(size_t n, float scale, unsigned seed) { std::mt19937 e(seed); std::normal_distribution<float> d(0.f, scale); std::vector<half> v(n); for (auto& x : v) x = __float2half(d(e)); return v; }

size_t part_bytes(int rows, int heads, size_t* sums) {
  *sums = (size_t(rows) * heads * 512 * 2 + 255) / 256 * 256;
  return *sums + (size_t(rows) * heads * 4 + 255) / 256 * 256;
}

// For every rank from a thread of its own: in long exchanges they tell each other where their buffers are.
template <class F> void each(F&& f) {
  std::vector<std::thread> ranks;
  for (int i = 0; i < W; ++i) ranks.emplace_back([&f, i] { OK(cudaSetDevice(i)); f(i); });
  for (auto& t : ranks) t.join();
}

OnecatMlaLatent576PrepDesc keep(int i, int rows, int heads, bool from_end) {
  const Rank& r = g[i];
  OnecatMlaLatent576PrepDesc p{};
  p.q_rope_in_fp16 = p.q_rope_out_fp16 = r.q; p.kv_a_raw_fp16 = r.raw; p.kv_norm_w_fp16 = r.norm; p.c_kv_cache_i8 = r.kv; p.c_kv_scales_fp32 = r.scales; p.k_rope_cache_fp16 = r.rope; p.cos_sin_cache = r.turns; p.block_table = r.table; p.token_to_seq = r.t2s; p.positions = r.positions;
  p.num_tokens = rows; p.num_q_heads = heads; p.q_in_stride = p.q_out_stride = 576; p.q_in_offset = p.q_out_offset = 512; p.q_in_halves = 1; p.max_position = kContext; p.max_blocks_per_seq = kBlocks; p.block_size = kBlock; p.dcp_size = W; p.dcp_rank = i; p.virtual_dummy_block = kBlocks + 4;
  p.phys_dummy_block = kBlocks / W + 1; p.write_paged = 1; p.norm_eps = 1e-5f;
  if (from_end) { p.cos_sin_cache = r.back; p.rope_rows = r.back_rows; }
  return p;
}

// 0: launch after launch. 1: in one trip. 2: the queries turned and the rows stored first, then in one trip.
// 3: all in one trip. 5: a long pass that reads and writes the peers' memory.
void go(int way, int rows, int heads) {
  size_t sums;
  const size_t part = part_bytes(rows, heads, &sums);
  OnecatMlaDcpLatent576AttnDesc a[W]{};
  OnecatMlaDcpCombineDesc c[W]{};
  for (int i = 0; i < W; ++i) {
    const Rank& r = g[i];
    a[i].q_fp16 = way == 0 ? r.q_all : r.q; a[i].c_kv_cache_i8 = r.kv; a[i].c_kv_scales_fp32 = r.scales; a[i].k_rope_cache_fp16 = r.rope; a[i].block_table = r.table; a[i].token_to_seq = r.t2s; a[i].query_start_loc = r.starts; a[i].positions = r.positions; a[i].topk_indices = r.picks;
    a[i].out_local_fp16 = r.partial; a[i].lse_local_fp32 = reinterpret_cast<float*>(r.partial + sums); a[i].workspace = r.work; a[i].workspace_bytes = kWork; a[i].peer_stride_bytes = part; a[i].num_tokens = rows; a[i].local_q_heads = heads; a[i].max_blocks_per_seq = kBlocks; a[i].block_size = kBlock; a[i].topk = kTopk;
    a[i].dcp_size = W; a[i].dcp_rank = i; a[i].virtual_dummy_block = kBlocks + 4; a[i].phys_dummy_block = kBlocks / W + 1; a[i].softmax_scale = 0.0625f;
    c[i].out_partials_fp16 = r.received; c[i].lse_partials_fp32 = reinterpret_cast<float*>(r.received + sums); c[i].attn_sink_fp32 = r.sink; c[i].out_fp16 = r.out[way & 1]; c[i].peer_stride_bytes = part; c[i].num_tokens = rows; c[i].num_q_heads = heads; c[i].head_dim = 512; c[i].num_shards = W; c[i].max_position = kContext;
  }
  if (way == 5) {
    each([&](int i) {
      a[i].out_local_fp16 = g[i].received; a[i].lse_local_fp32 = reinterpret_cast<float*>(g[i].received + sums);
      ST(onecat_attn_mla_dcp_latent576_p2p(g[i].sess, g[i].comm, &a[i], g[i].st));
      ST(onecat_attn_mla_dcp_combine_invrope(&c[i], g[i].st));
    });
    return;
  }
  if (way > 0) {
    for (int i = 0; i < W; ++i) {
      OK(cudaSetDevice(i));
      const auto p = keep(i, rows, heads, way == 3);
      if (way == 2) ST(onecat_attn_mla_latent576_prep_fp16(&p, g[i].st));
      if (way == 3) { ST(onecat_attn_mla_latent576_one_trip(g[i].sess, g[i].comm, &p, &a[i], &c[i], g[i].st)); }
      else ST(onecat_attn_mla_dcp_latent576_ll_fused(g[i].sess, g[i].comm, &a[i], &c[i], g[i].st));
    }
    return;
  }
  each([&](int i) {
    ST(onecat_comm_all_gather(g[i].comm, g[i].q, g[i].q_all, size_t(rows) * heads * 576, ONECAT_DTYPE_FP16, g[i].st));
    ST(onecat_attn_mla_dcp_latent576(g[i].sess, &a[i], g[i].st));
    ST(onecat_comm_all_to_all(g[i].comm, g[i].partial, g[i].received, part / 2, ONECAT_DTYPE_FP16, g[i].st));
    ST(onecat_attn_mla_dcp_combine_invrope(&c[i], g[i].st));
  });
}

void sync() { for (Rank& r : g) OK(cudaStreamSynchronize(r.cs)); }

// `context`: tokens that are there; every row stands at one of the last places.
int run(int rows, int heads, int context, int round, bool store) {
  std::mt19937 e(rows * 100 + heads + round);
  std::vector<int32_t> positions(rows), picks(size_t(rows) * kTopk, -1);
  for (int t = 0; t < rows; ++t) {
    positions[t] = context - rows + t;
    std::vector<int32_t> all(positions[t] + 1);
    for (int k = 0; k <= positions[t]; ++k) all[k] = k;
    std::shuffle(all.begin(), all.end(), e);
    const size_t n = std::min<size_t>(all.size(), kTopk - 4);
    std::sort(all.begin(), all.begin() + n);
    std::copy(all.begin(), all.begin() + n, picks.begin() + size_t(t) * kTopk);
  }
  for (int i = 0; i < W; ++i) {
    OK(cudaSetDevice(i));
    fill(g[i], g[i].positions, positions); fill(g[i], g[i].picks, picks);
    std::vector<int32_t> from_end(positions.size()); for (size_t t = 0; t < positions.size(); ++t) from_end[t] = kContext - 1 - positions[t];
    fill(g[i], g[i].back_rows, from_end);
    fill(g[i], g[i].q, halves(size_t(rows) * heads * 576, 1.0f, 500 + i * 7 + round));
  }
  int bad = 0;
  if (store) {
    const auto row = [&](int i, int t) { const int vb = positions[t] / kBlock; return vb % W == i ? (vb / W) * kBlock + positions[t] % kBlock : -1; };
    go(2, rows, heads);
    sync();
    std::vector<std::vector<int8_t>> kept(W);
    for (int i = 0; i < W; ++i) {
      OK(cudaSetDevice(i));
      kept[i] = down(g[i], g[i].kv, g[i].cached * 512);
      for (int t = 0; t < rows; ++t) if (const int at = row(i, t); at >= 0) {
        OK(cudaMemsetAsync(g[i].kv + size_t(at) * 512, 1, 512, g[i].cs)); OK(cudaMemsetAsync(g[i].scales + size_t(at) * 8, 0, 32, g[i].cs)); OK(cudaMemsetAsync(g[i].rope + size_t(at) * 64, 0, 128, g[i].cs));
      }
      fill(g[i], g[i].q, halves(size_t(rows) * heads * 576, 1.0f, 500 + i * 7 + round));  // Not turned again.
    }
    go(3, rows, heads);
    sync();
    for (int i = 0; i < W; ++i) { OK(cudaSetDevice(i)); if (down(g[i], g[i].kv, g[i].cached * 512) != kept[i]) ++bad, std::printf("FAIL rank %d stores other rows\n", i); }
  } else {
    go(0, rows, heads);
    go(rows < 40 ? 1 : 5, rows, heads);
    sync();
  }
  double off = 0, size = 0;
  for (int i = 0; i < W; ++i) {
    OK(cudaSetDevice(i));
    const auto x = down(g[i], g[i].out[0], size_t(rows) * heads * 512), y = down(g[i], g[i].out[1], size_t(rows) * heads * 512);
    for (size_t k = 0; k < x.size(); ++k) {
      const double p = __half2float(x[k]), q = __half2float(y[k]);
      if (!std::isfinite(q)) bad = 1;
      off = std::max(off, std::fabs(p - q)); size = std::max(size, std::fabs(p));
    }
  }
  if (off > 4e-3 * size || size < 1e-3) bad = 1;
  std::printf("%s %2d heads, %2d rows, context %d%s: off by %.1e of %.1e\n", bad ? "FAIL" : "ok  ", heads, rows, context, store ? ", rows stored" : "", off, size);
  std::fflush(stdout);
  return bad;
}

void bench(int rows, int heads) {
  double us[4];
  for (int way : {0, 1, 2, 3}) {
    constexpr int kTimes = 200;
    cudaEvent_t a[W], b[W];
    for (int i = 0; i < 10; ++i) go(way, rows, heads);
    for (int i = 0; i < W; ++i) { OK(cudaSetDevice(i)); OK(cudaEventCreate(&a[i])); OK(cudaEventCreate(&b[i])); OK(cudaEventRecord(a[i], g[i].cs)); }
    for (int i = 0; i < kTimes; ++i) go(way, rows, heads);
    for (int i = 0; i < W; ++i) { OK(cudaSetDevice(i)); OK(cudaEventRecord(b[i], g[i].cs)); }
    sync();
    float ms = 0;
    OK(cudaEventElapsedTime(&ms, a[0], b[0]));
    us[way] = ms * 1e3 / kTimes;
  }
  std::printf("%2d heads, %d rows: %.1f us in four launches or more, %.1f us together; with the rows to store %.1f us in two steps, %.1f us in one (one host thread starts all ranks but for the four launches)\n", heads, rows, us[0], us[1], us[2], us[3]);
}

// The kernel alone in passes of 31 rows, which the kernel for short passes takes, and in one of 512. Then both ways.
void long_bench() {
  double us[4];
  for (int way : {0, 1, 2, 3}) {
    const auto one = [&] {
      if (way >= 2) return go(way == 2 ? 0 : 5, 512, 8);
      size_t sums;
      const size_t part = part_bytes(512, 8, &sums);
      for (int i = 0; i < W; ++i) for (int first = 0; first < 512; first += way == 0 ? 31 : 512) {
        const Rank& r = g[i];
        OK(cudaSetDevice(i));
        OnecatMlaDcpLatent576AttnDesc a{};
        a.q_fp16 = r.q_all; a.c_kv_cache_i8 = r.kv; a.c_kv_scales_fp32 = r.scales; a.k_rope_cache_fp16 = r.rope; a.block_table = r.table; a.token_to_seq = r.t2s; a.query_start_loc = r.starts; a.positions = r.positions; a.token_offset = first; a.topk_indices = r.picks + size_t(first) * kTopk;
        a.out_local_fp16 = r.partial; a.lse_local_fp32 = reinterpret_cast<float*>(r.partial + sums); a.workspace = nullptr; a.peer_stride_bytes = part; a.num_tokens = way == 0 ? std::min(31, 512 - first) : 512; a.local_q_heads = 8; a.max_blocks_per_seq = kBlocks; a.block_size = kBlock; a.topk = kTopk;
        a.dcp_size = W; a.dcp_rank = i; a.virtual_dummy_block = kBlocks + 4; a.phys_dummy_block = kBlocks / W + 1; a.softmax_scale = 0.0625f;
        ST(onecat_attn_mla_dcp_latent576(r.sess, &a, r.st));
      }
    };
    constexpr int kTimes = 40;
    cudaEvent_t a, b;
    for (int i = 0; i < 4; ++i) one();
    OK(cudaSetDevice(0)); OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); OK(cudaEventRecord(a, g[0].cs));
    for (int i = 0; i < kTimes; ++i) one();
    OK(cudaSetDevice(0)); OK(cudaEventRecord(b, g[0].cs));
    sync();
    float ms = 0;
    OK(cudaEventElapsedTime(&ms, a, b));
    us[way] = ms * 1e3 / kTimes;
  }
  std::printf(" 8 heads, 512 rows over 2,044 tokens each: the kernel for short passes %.0f us, the one for long ones %.0f us; with both exchanges %.0f us, in the peers' memory %.0f us\n", us[0], us[1], us[2], us[3]);
}

}  // namespace

int main(int argc, char** argv) {
  // As in the engine: a rank that loads a kernel would wait for one that waits for it.
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  int gpus = 0;
  if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus < W) { std::puts("four GPUs needed"); return 77; }
  OnecatSession sessions[W];
  OnecatComm comms[W];
  for (int i = 0; i < W; ++i) ST(onecat_session_create(i, &sessions[i]));
  ST(onecat_comm_create_local_p2p(sessions, W, comms));
  if (!onecat_comm_has_nvlink_p2p(comms[0])) { std::puts("no NVLink between them"); return 77; }
  std::vector<int32_t> table(kBlocks);
  for (int i = 0; i < kBlocks; ++i) table[i] = i;
  const size_t cached = size_t(kBlocks / W + 2) * kBlock;
  for (int i = 0; i < W; ++i) {
    Rank& r = g[i];
    OK(cudaSetDevice(i));
    r.sess = sessions[i]; r.comm = comms[i]; r.st = onecat_session_comm_stream(r.sess); r.cs = onecat::detail::unwrap_stream(r.st);
    const size_t most = size_t(kMostRows) * kMostHeads;
    size_t sums;
    const size_t part = part_bytes(kMostRows, kMostHeads, &sums);
    r.q = room<half>(most * 576); r.q_all = room<half>(W * most * 576); r.out[0] = room<half>(most * 512); r.out[1] = room<half>(most * 512);
    r.partial = room<char>(W * part); r.received = room<char>(W * part); r.work = room<char>(kWork); r.positions = room<int32_t>(kMostRows); r.back_rows = room<int32_t>(kMostRows); r.picks = room<int32_t>(size_t(kMostRows) * kTopk);
    fill(r, r.table = room<int32_t>(kBlocks), table); fill(r, r.t2s = room<int32_t>(kMostRows), std::vector<int32_t>(kMostRows, 0)); fill(r, r.starts = room<int32_t>(2), std::vector<int32_t>{0, kMostRows});
    std::mt19937 e(77 + i);
    std::vector<int8_t> kv(cached * 512);
    for (auto& x : kv) x = int8_t(int(e() % 255) - 127);
    std::vector<float> scales(cached * 8), sink(kMostHeads);
    for (auto& x : scales) x = 0.004f + 0.00001f * (e() % 400);
    for (auto& x : sink) x = 0.01f * (e() % 300);
    std::vector<float> turns(size_t(kContext) * 64);
    for (int p = 0; p < kContext; ++p) for (int k = 0; k < 32; ++k) { const double a = p * std::pow(1e4, -k / 32.0); turns[size_t(p) * 64 + k] = float(std::cos(a)); turns[size_t(p) * 64 + 32 + k] = float(std::sin(a)); }
    std::vector<float> back(turns.size()); for (int p = 0; p < kContext; ++p) std::copy_n(&turns[size_t(p) * 64], 64, &back[size_t(kContext - 1 - p) * 64]);
    fill(r, r.back = room<float>(back.size()), back); fill(r, r.turns = room<float>(turns.size()), turns); fill(r, r.raw = room<half>(size_t(kMostRows) * 576), halves(size_t(kMostRows) * 576, 1.2f, 41)); fill(r, r.norm = room<half>(512), halves(512, 0.8f, 42)); r.cached = cached;
    fill(r, r.kv = room<int8_t>(kv.size()), kv); fill(r, r.scales = room<float>(scales.size()), scales); fill(r, r.rope = room<half>(cached * 64), halves(cached * 64, 0.7f, 900 + i)); fill(r, r.sink = room<float>(kMostHeads), sink);
    OnecatMlaDcpLatent576AttnDesc none{}; OnecatMlaDcpCombineDesc no{};
    ST(onecat_attn_mla_dcp_latent576_ll_fused(r.sess, r.comm, &none, &no, r.st));
  }
  int bad = 0;
  for (int heads : {8, 16}) for (int rows : {1, 2, 5, 8, 13, 20}) for (int context : {40, 1500, kContext}) for (bool store : {false, true}) bad += run(rows, heads, context, context % 7, store);
  for (int rows : {40, 100, 512}) for (int context : {600, kContext}) bad += run(rows, 8, context, context % 7, false);
  if (argc > 1 && !std::strcmp(argv[1], "--bench")) long_bench();
  if (argc > 1 && !std::strcmp(argv[1], "--bench")) for (int heads : {8, 16}) for (int rows : {1, 3, 5, 8}) bench(rows, heads);
  std::puts(bad ? "FAILED" : "PASSED");
  return bad != 0;
}
