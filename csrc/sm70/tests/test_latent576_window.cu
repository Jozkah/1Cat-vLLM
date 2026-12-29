// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_attn_mla_latent576_window against a reference on the host in FP64: requests that begin at 0, inside
// their first window and behind it, blocks with tokens of two requests, a short last block, with and without a
// sink, nothing written outside. onecat_attn_mla_latent576_earlier_rows of four ranks against the rows that
// were stored. With --bench, the time of 4,096 tokens.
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
#include <vector>

namespace {

#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)
constexpr int H = 16, ROW = 576, LAT = 512;
OnecatSession sess;
OnecatStream st;
int bad = 0;

std::vector<half> noise(size_t n, float scale, unsigned seed) { std::mt19937 g(seed); std::normal_distribution<float> d(0.f, scale); std::vector<half> v(n); for (auto& x : v) x = __float2half(d(g)); return v; }
template <class T> T* up(const std::vector<T>& v) { T* p; OK(cudaMalloc(&p, v.size() * sizeof(T))); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); OK(cudaDeviceSynchronize()); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); OK(cudaDeviceSynchronize()); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
void check(bool good, const char* what, double worst) { std::printf("%s %s: %.2e\n", good ? "ok  " : "FAIL", what, worst); std::fflush(stdout); bad += !good; }

struct Request { int from, tokens; };

void attention(const std::vector<Request>& rs, int window, bool with_sink) {
  std::vector<int32_t> seq, starts{0}, pos;
  for (size_t r = 0; r < rs.size(); ++r) { for (int i = 0; i < rs[r].tokens; ++i) { seq.push_back(int(r)); pos.push_back(rs[r].from + i); } starts.push_back(int(seq.size())); }
  const int n = int(seq.size());
  const auto q = noise(size_t(n) * H * ROW, 0.7f, 1), rows = noise(size_t(n) * ROW, 1.f, 2), earlier = noise(rs.size() * window * ROW, 1.f, 3);
  std::vector<float> sink(H);
  for (int h = 0; h < H; ++h) sink[h] = 0.4f * (h % 9) - 1.f;
  constexpr size_t kGuard = 512;
  const size_t all = size_t(n) * H * LAT;
  half *dq = up(q), *dr = up(rows), *de = up(earlier), *out = up(std::vector<half>(all + 2 * kGuard, __float2half(7.f)));
  float* ds = up(sink);
  int32_t *dt = up(seq), *dst = up(starts), *dp = up(pos);
  OnecatMlaLatent576WindowDesc d{};
  d.q_fp16 = dq; d.rows_fp16 = dr; d.earlier_fp16 = de; d.attn_sink_fp32 = with_sink ? ds : nullptr; d.out_fp16 = out + kGuard; d.token_to_seq = dt; d.query_start_loc = dst; d.positions = dp; d.num_tokens = n; d.num_q_heads = H; d.window = window; d.softmax_scale = 1.f / 16;
  ST(onecat_attn_mla_latent576_window(&d, st));
  const auto got = down(out, all + 2 * kGuard);
  size_t outside = 0;
  for (size_t i = 0; i < kGuard; ++i) outside += __half2float(got[i]) != 7.f || __half2float(got[kGuard + all + i]) != 7.f;
  double worst = 0;
  for (int t = 0; t < n; ++t) {
    if (t > 40 && t < n - 40 && t % 97 != 0 && std::abs(t - starts[seq[t]]) > 6) continue;  // Some of the middle.
    const int r = seq[t], from = rs[r].from, p = pos[t], lo = std::max(0, p - window + 1);
    std::vector<const half*> keys;
    for (int k = lo; k <= p; ++k) keys.push_back(k >= from ? &rows[size_t(starts[r] + k - from) * ROW] : &earlier[(size_t(r) * window + window - (from - k)) * ROW]);
    for (int h = 0; h < H; h += 3) {
      const half* qq = &q[(size_t(t) * H + h) * ROW];
      std::vector<double> s;
      double top = with_sink ? double(sink[h]) : -1e300;
      for (const half* k : keys) { double v = 0; for (int i = 0; i < ROW; ++i) v += double(__half2float(qq[i])) * __half2float(k[i]); s.push_back(v / 16); top = std::max(top, s.back()); }
      double z = with_sink ? std::exp(sink[h] - top) : 0, e = 0, size = 0;
      std::vector<double> o(LAT);
      for (size_t k = 0; k < keys.size(); ++k) { const double w = std::exp(s[k] - top); z += w; for (int i = 0; i < LAT; ++i) o[i] += w * __half2float(keys[k][i]); }
      for (int i = 0; i < LAT; ++i) { const double want = o[i] / z, is = __half2float(got[kGuard + (size_t(t) * H + h) * LAT + i]); e += (is - want) * (is - want); size += want * want; }
      worst = std::max(worst, std::sqrt(e / size));
    }
  }
  char what[160];
  std::snprintf(what, sizeof what, "%zu requests, %d tokens, the first from %d, window %d%s, %zu written outside", rs.size(), n, rs[0].from, window, with_sink ? ", a sink" : "", outside);
  check(worst < 4e-3 && outside == 0, what, worst);
  for (void* p : {(void*)dq, (void*)dr, (void*)de, (void*)out, (void*)ds, (void*)dt, (void*)dst, (void*)dp}) OK(cudaFree(p));
}

void earlier_rows() {
  constexpr int W = 4, B = 16, kWindow = 512, kStride = 80, kBlocks = 120;
  const std::vector<Request> rs{{700, 5}, {0, 3}, {100, 4}, {1200, 2}};
  const std::vector<int32_t> row_of{2, 0, 3, 1};
  std::vector<int32_t> starts{0}, pos, rows, table(size_t(4) * kStride, kBlocks);
  int next = 0;
  for (size_t r = 0; r < rs.size(); ++r) {
    for (int i = 0; i < rs[r].tokens; ++i) { pos.push_back(rs[r].from + i); rows.push_back(row_of[r]); }
    starts.push_back(int(pos.size()));
    for (int b = std::max(0, rs[r].from - kWindow) / B; b * B < rs[r].from + rs[r].tokens; ++b) table[size_t(row_of[r]) * kStride + b] = (next++ * 7) % kBlocks;
  }
  const size_t phys = size_t(kBlocks / W + 1) * B, all = rs.size() * kWindow * ROW;
  std::vector<double> sum(all);
  std::vector<int> givers(rs.size() * kWindow);
  std::vector<std::vector<int8_t>> kv(W); std::vector<std::vector<float>> scale(W); std::vector<std::vector<half>> rope(W);
  int32_t *dst = up(starts), *dp = up(pos), *dr = up(rows), *dt = up(table);
  for (int w = 0; w < W; ++w) {
    std::mt19937 g(50 + w);
    kv[w].resize(phys * LAT); for (auto& x : kv[w]) x = int8_t(int(g() % 255) - 127);
    scale[w].resize(phys * 8); for (auto& x : scale[w]) x = 0.004f + 0.00001f * (g() % 400);
    rope[w] = noise(phys * 64, 1.f, 60 + w);
    half* out = up(std::vector<half>(all, __float2half(3.f)));
    OnecatMlaLatent576EarlierDesc d{};
    d.c_kv_cache_i8 = up(kv[w]); d.c_kv_scales_fp32 = up(scale[w]); d.k_rope_cache_fp16 = up(rope[w]); d.block_table = dt; d.token_to_row = dr; d.query_start_loc = dst; d.positions = dp; d.out_fp16 = out;
    d.num_seqs = int(rs.size()); d.window = kWindow; d.max_blocks_per_seq = kStride; d.block_size = B; d.dcp_size = W; d.dcp_rank = w; d.virtual_dummy_block = kBlocks;
    ST(onecat_attn_mla_latent576_earlier_rows(&d, st));
    const auto got = down(out, all);
    for (size_t i = 0; i < all; ++i) sum[i] += __half2float(got[i]);
    for (size_t r = 0; r < givers.size(); ++r) for (int i = 0; i < ROW; ++i) if (__half2float(got[r * ROW + i]) != 0.f) { ++givers[r]; break; }
    OK(cudaFree(out));
  }
  double worst = 0; int wrong = 0;
  for (size_t r = 0; r < rs.size(); ++r) for (int j = 0; j < kWindow; ++j) {
    const int p = rs[r].from - kWindow + j;
    const size_t at = r * kWindow + j;
    wrong += givers[at] != (p >= 0 ? 1 : 0);
    if (p < 0) continue;
    const int vb = table[size_t(row_of[r]) * kStride + p / B], w = vb % W;
    const size_t phys_row = size_t(vb / W) * B + p % B;
    for (int i = 0; i < LAT; ++i) worst = std::max(worst, std::fabs(sum[at * ROW + i] - double(kv[w][phys_row * LAT + i]) * scale[w][phys_row * 8 + i / 64]));
    for (int i = 0; i < 64; ++i) worst = std::max(worst, std::fabs(sum[at * ROW + LAT + i] - __half2float(rope[w][phys_row * 64 + i])));
  }
  char what[96];
  std::snprintf(what, sizeof what, "earlier rows of four ranks, %d not from one rank alone", wrong);
  check(worst < 1e-3 && wrong == 0, what, worst);
}

void bench() {
  for (const int n : {512, 4096}) {
    std::vector<int32_t> pos(n);
    for (int i = 0; i < n; ++i) pos[i] = 9000 + i;
    half *q = up(noise(size_t(n) * H * ROW, 0.7f, 1)), *rows = up(noise(size_t(n) * ROW, 1.f, 2)), *earlier = up(noise(size_t(512) * ROW, 1.f, 3)), *out = up(std::vector<half>(size_t(n) * H * LAT));
    OnecatMlaLatent576WindowDesc d{};
    d.q_fp16 = q; d.rows_fp16 = rows; d.earlier_fp16 = earlier; d.attn_sink_fp32 = up(std::vector<float>(H, 0.5f)); d.out_fp16 = out; d.token_to_seq = up(std::vector<int32_t>(n, 0)); d.query_start_loc = up(std::vector<int32_t>{0, n}); d.positions = up(pos); d.num_tokens = n; d.num_q_heads = H; d.window = 512; d.softmax_scale = 1.f / 16;
    const cudaStream_t cs = onecat::detail::unwrap_stream(st);
    cudaEvent_t a, b;
    ST(onecat_attn_mla_latent576_window(&d, st));
    OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); OK(cudaEventRecord(a, cs));
    for (int i = 0; i < 20; ++i) ST(onecat_attn_mla_latent576_window(&d, st));
    OK(cudaEventRecord(b, cs)); OK(cudaEventSynchronize(b));
    float ms;
    OK(cudaEventElapsedTime(&ms, a, b));
    std::printf("%d tokens over a window of 512, 16 heads: %.0f us\n", n, ms * 50);
  }
}

}  // namespace

int main(int argc, char** argv) {
  ST(onecat_session_create(0, &sess)); ST(onecat_stream_create(sess, 0, &st)); OK(cudaSetDevice(0));
  for (bool sink : {false, true}) {
    attention({{0, 1}}, 512, sink); attention({{0, 700}}, 512, sink); attention({{3, 70}}, 512, sink); attention({{9000, 1100}}, 512, sink);
    attention({{0, 30}, {505, 41}, {100, 6}, {9000, 1}, {8000, 133}, {510, 5}}, 512, sink);
  }
  attention({{40, 90}, {0, 50}}, 16, true);
  attention({{40, 90}, {0, 50}}, 33, true);
  earlier_rows();
  OnecatMlaLatent576WindowDesc none{};
  none.num_tokens = 1;
  if (onecat_attn_mla_latent576_window(&none, st) != ONECAT_ERR_INVALID_ARG) check(false, "took nothing", 0);
  if (argc > 1 && !std::strcmp(argv[1], "--bench")) bench();
  std::printf(bad ? "%d FAILED\n" : "PASSED\n", bad);
  return bad != 0;
}
