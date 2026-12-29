// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The index with one key for a pool of tokens against a reference on the host. One GPU stands in for
// the four of a DCP group, one after the other: keys kept over steps that end inside a pool, blocks
// spread at random, scores, the choice among all ranks and the list of the last positions. With
// --bench, times for a long prompt and for decode rounds.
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

constexpr int R = 4, D = 128, H = 16, P = 4, B = 16, K = 2048, EACH = 512, POS = 131072;
constexpr float EPS = 1e-5f, WS = 1.0f / 45.2548f;
int fails = 0;
OnecatSession sess;
OnecatStream st;

#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)

template <class T> struct Buf {
  T* p = nullptr;
  size_t n = 0;
  explicit Buf(size_t count) : n(count) { OK(cudaMalloc(&p, n * sizeof(T) + 64)); OK(cudaMemset(p, 0, n * sizeof(T))); }
  explicit Buf(const std::vector<T>& v) : Buf(v.size()) { put(v); }
  ~Buf() { cudaFree(p); }
  Buf(const Buf&) = delete;
  void put(const std::vector<T>& v) { OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); OK(cudaDeviceSynchronize()); }
  std::vector<T> get() const { std::vector<T> v(n); OK(cudaDeviceSynchronize()); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};

std::vector<half> noise(size_t n, float scale, unsigned seed) {
  std::mt19937 g(seed); std::normal_distribution<float> d(0.f, scale);
  std::vector<half> v(n); for (auto& x : v) x = __float2half(d(g)); return v;
}
unsigned order(half h) {
  const unsigned raw = __half_as_ushort(h);
  return raw == 0xFC00u || (raw & 0x7FFFu) > 0x7C00u ? 0u : (raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u)) & 0xFFFFu;
}
void check(bool good, const char* what, double worst) {
  std::printf("%s %s (%.2e)\n", good ? "ok  " : "FAIL", what, worst); fails += !good;
}

struct Weights {
  std::vector<half> norm = noise(D, 0.2f, 1), value = noise(D * D, 0.09f, 2), gate = noise(D * D, 0.09f, 3), bias = noise(P * D, 0.5f, 4), pnorm = noise(D, 0.2f, 5);
  std::vector<float> cs = std::vector<float>(size_t(POS) * 64);
  Weights() {
    for (auto& x : norm) x = __float2half(1.f + __half2float(x));
    for (auto& x : pnorm) x = __float2half(1.f + __half2float(x));
    for (int p = 0; p < POS; ++p) for (int i = 0; i < 32; ++i) {
      const double a = p * std::pow(1e7, -i / 32.0); cs[size_t(p) * 64 + i] = float(std::cos(a)); cs[size_t(p) * 64 + 32 + i] = float(std::sin(a)); }
  }
};

void rms(float* x, const std::vector<half>& w) {
  double s = 0; for (int i = 0; i < D; ++i) s += double(x[i]) * x[i];
  const double inv = 1.0 / std::sqrt(s / D + EPS); for (int i = 0; i < D; ++i) x[i] = float(x[i] * inv * __half2float(w[i]));
}
void turn(float* x, const float* cs) {
  for (int i = 0; i < 32; ++i) { const float a = x[64 + 2 * i], b = x[65 + 2 * i]; x[64 + 2 * i] = a * cs[i] - b * cs[32 + i]; x[65 + 2 * i] = b * cs[i] + a * cs[32 + i]; }
}
void pool_of(const Weights& w, const float* members, int first, float* out) {
  std::vector<double> v(P * D), g(P * D);
  for (int m = 0; m < P; ++m) for (int d = 0; d < D; ++d) {
    double a = 0, b = 0; for (int k = 0; k < D; ++k) { a += double(__half2float(w.value[d * D + k])) * members[m * D + k]; b += double(__half2float(w.gate[d * D + k])) * members[m * D + k]; }
    v[m * D + d] = a; g[m * D + d] = b + __half2float(w.bias[m * D + d]); }
  for (int d = 0; d < D; ++d) {
    double top = -1e30, all = 0, sum = 0; for (int m = 0; m < P; ++m) top = std::max(top, g[m * D + d]);
    for (int m = 0; m < P; ++m) { const double e = std::exp(g[m * D + d] - top); all += e; sum += e * v[m * D + d]; }
    out[d] = float(sum / all); }
  rms(out, w.pnorm); turn(out, &w.cs[size_t(first) * 64]);
}

struct Row { int seq, pos; };

void correctness() {
  const Weights w;
  constexpr int S = 3, LB = 256, VB = 1024;
  std::mt19937 g(11);
  std::vector<int> perm(VB - 1), table(S * LB, -1); for (int i = 0; i < VB - 1; ++i) perm[i] = i;
  std::shuffle(perm.begin(), perm.end(), g);
  for (int i = 0; i < S * LB; ++i) table[i] = perm[i];
  std::vector<std::vector<Row>> steps(2);
  for (int p = 0; p < 2001; ++p) steps[0].push_back({0, p});
  for (int p = 0; p < 37; ++p) steps[0].push_back({1, p});
  steps[0].push_back({-1, -1});
  for (int p = 2001; p < 2900; ++p) steps[1].push_back({0, p});
  for (int p = 0; p < 699; ++p) steps[1].push_back({2, p});
  int len[S] = {2900, 37, 699};
  for (int i = 0; i < 6; ++i) { std::vector<Row> r; for (int s = 0; s < S; ++s) r.push_back({s, len[s]++}); steps.push_back(r); }
  std::vector<std::vector<float>> tok(S, std::vector<float>(3000 * D)), pools(S, std::vector<float>(800 * D));

  Buf<half> norm(w.norm), value(w.value), gate(w.gate), bias(w.bias), pnorm(w.pnorm);
  Buf<float> cs(w.cs); Buf<int> bt(table);
  std::vector<float> turned(w.cs.size()); for (int p = 0; p < POS; ++p) std::copy_n(&w.cs[size_t(p) * 64], 64, &turned[size_t(POS - 1 - p) * 64]);
  Buf<float> back(turned);  // The same table from its end, for every other step.
  std::vector<Buf<half>*> tk; std::vector<Buf<int8_t>*> pk; std::vector<Buf<float>*> ps;
  for (int r = 0; r < R; ++r) { tk.push_back(new Buf<half>(size_t(VB / R) * B * D)); pk.push_back(new Buf<int8_t>(size_t(VB / R) * (B / P) * D)); ps.push_back(new Buf<float>(size_t(VB / R) * (B / P) * 2)); }
  std::vector<int> now(S, 0);
  double worst_tok = 0, worst_pool = 0, worst_score = 0, worst_long = 0; long hidden_seen = 0; long bad_sel = 0, bad_few = 0, bad_recent = 0, bad_owned = 0, cut_rows = 0;
  for (size_t step = 0; step < steps.size(); ++step) {
    const auto& rows = steps[step]; const int M = int(rows.size());
    std::vector<int> t2s(M), pos(M); for (int i = 0; i < M; ++i) { t2s[i] = rows[i].seq; pos[i] = rows[i].pos; if (rows[i].seq >= 0) now[rows[i].seq] = rows[i].pos + 1; }
    const auto raw = noise(size_t(M) * D, 2.f, 100 + step), q = noise(size_t(M) * H * D, 1.f, 200 + step), hw = noise(size_t(M) * H, 1.f, 300 + step);
    const bool moved = step % 2 == 1; std::vector<int> from_end(M), first(M); for (int i = 0; i < M; ++i) { from_end[i] = POS - 1 - pos[i]; first[i] = from_end[i] + P - 1; }
    Buf<int> d_turn(from_end), d_first(first); const float* table_of = moved ? back.p : cs.p; const int* turn_of = moved ? d_turn.p : nullptr;
    Buf<int> d_t2s(t2s), d_pos(pos), d_len(now); Buf<half> d_raw(raw), d_q(q), d_w(hw);
    for (int i = 0; i < M; ++i) if (rows[i].seq >= 0) {
      float* x = &tok[rows[i].seq][size_t(rows[i].pos) * D]; for (int d = 0; d < D; ++d) x[d] = __half2float(raw[size_t(i) * D + d]); rms(x, w.norm);
      if ((rows[i].pos + 1) % P == 0) pool_of(w, x - (P - 1) * D, rows[i].pos - (P - 1), &pools[rows[i].seq][size_t(rows[i].pos / P) * D]); }
    const int stride = LB * (B / P);
    Buf<uint64_t> pairs(size_t(R) * M * EACH); Buf<int> out(size_t(M) * K), last(M), recent(size_t(M) * 512);
    std::vector<std::vector<half>> scores(R); std::vector<std::vector<int>> lb(R), cnt(R);
    std::vector<std::vector<int8_t>> hk(R); std::vector<std::vector<float>> hs(R);
    for (int r = 0; r < R; ++r) {
      OnecatPooledIndexKeysDesc k{}; k.k_raw_fp16 = d_raw.p; k.k_norm_w_fp16 = norm.p; k.value_w_fp16 = value.p; k.gate_w_fp16 = gate.p; k.member_bias_fp16 = bias.p; k.pool_norm_w_fp16 = pnorm.p; k.cos_sin_cache = table_of; k.first_rows = moved ? d_first.p : nullptr;
      k.token_keys_fp16 = tk[r]->p; k.pool_keys_i8 = pk[r]->p; k.pool_scales_fp32 = ps[r]->p; k.block_table = bt.p; k.token_to_seq = d_t2s.p; k.positions = d_pos.p; k.num_tokens = M; k.dim = D; k.pool = P; k.max_position = POS;
      k.max_blocks_per_seq = LB; k.block_size = B; k.dcp_size = R; k.dcp_rank = r; k.virtual_dummy_block = VB - 1; k.phys_dummy_block = VB / R - 1; k.norm_eps = EPS;
      ST(onecat_attn_pooled_index_keys(&k, st));
      Buf<int> olb(S * LB), oc(S); Buf<half> sc(size_t(M) * stride);
      OnecatPooledIndexScoreDesc s{}; s.q_fp16 = d_q.p; s.weights_fp16 = d_w.p; s.cos_sin_cache = cs.p; s.pool_keys_i8 = pk[r]->p; s.pool_scales_fp32 = ps[r]->p; s.block_table = bt.p; s.token_to_seq = d_t2s.p; s.positions = d_pos.p; s.seq_lens = d_len.p;
      s.owned_lb = olb.p; s.owned_counts = oc.p; s.out_scores_fp16 = sc.p; s.out_last_visible = last.p; s.num_rows = M; s.num_seqs = S; s.heads = H; s.dim = D; s.pool = P; s.max_position = POS; s.max_blocks_per_seq = LB; s.max_owned_blocks = LB;
      s.block_size = B; s.score_stride = stride; s.dcp_size = R; s.dcp_rank = r; s.virtual_dummy_block = VB - 1; s.phys_dummy_block = VB / R - 1; s.weight_scale = WS;
      ST(onecat_attn_pooled_index_score(&s, st));
      OnecatMlaTopkLocalDesc t{}; t.scores_fp16 = sc.p; t.token_to_seq = d_t2s.p; t.positions = last.p; t.owned_lb = olb.p; t.owned_counts = oc.p; t.out_pairs_u64 = pairs.p + size_t(r) * M * EACH; t.num_rows = M; t.score_stride = stride; t.max_owned_blocks = LB;
      t.page_size_comp = B / P; t.ratio = P; t.elem_group_size = 1; t.topk = EACH;
      ST(onecat_attn_mla_index_topk_local(&t, st));
      scores[r] = sc.get();
      if (r == 0) { // Rows that read all of their pools have none to score.
        Buf<half> q3(q); Buf<float> w3(size_t(M) * H); Buf<int> all3(M); const auto some = last.get();
        ST(onecat_attn_pooled_index_queries(q3.p, d_w.p, w3.p, all3.p, table_of, d_pos.p, turn_of, M, H, P, POS, WS, K / P - 1, st));
        const auto few = all3.get();
        for (int i = 0; i < M; ++i) bad_few += few[i] != (rows[i].pos / P <= K / P - 1 ? -1 : some[i]);
      }
      { // The scorer for long passes, on the lists that are there already.
        Buf<half> q2(q), sc2(size_t(M) * stride); Buf<float> w2(size_t(M) * H); Buf<int> last2(M);
        ST(onecat_attn_pooled_index_queries(q2.p, d_w.p, w2.p, last2.p, table_of, d_pos.p, turn_of, M, H, P, POS, WS, 0, st));
        OnecatMlaIndexInt8Desc l{}; l.q_idx_fp16 = q2.p; l.k_idx_cache_i8 = pk[r]->p; l.k_idx_scales_fp32 = ps[r]->p; l.q_weights_fp32 = w2.p; l.block_table = bt.p; l.token_to_seq = d_t2s.p; l.positions = last2.p; l.out_scores_fp16 = sc2.p; l.out_owned_lb = olb.p; l.out_owned_counts = oc.p;
        l.num_seqs = S; l.num_rows = M; l.idx_heads = H; l.page_size_comp = B / P; l.max_blocks_per_seq = LB; l.max_owned_blocks = LB; l.ratio = P; l.max_comp_len = LB * (B / P); l.score_stride = stride; l.dcp_size = R; l.dcp_rank = r; l.virtual_dummy_block = VB - 1; l.phys_dummy_block = VB / R - 1; l.q_is_ag_layout = 0x10;
        ST(onecat_attn_mla_index_score_int8_dcp(sess, &l, st)); const auto other = sc2.get(); const auto lists = olb.get(), counts = oc.get();
        for (int i = 0; i < M; ++i) if (rows[i].seq >= 0) for (int c = 0; c < counts[rows[i].seq] * (B / P); ++c) {
          const int id = lists[rows[i].seq * LB + c / (B / P)] * (B / P) + c % (B / P); const float a = __half2float(scores[r][size_t(i) * stride + c]), b = __half2float(other[size_t(i) * stride + c]);
          if (id < rows[i].pos / P) worst_long = std::max(worst_long, double(std::fabs(a - b)) / (std::fabs(a) + 0.05)); else hidden_seen += b > -60000.f; }
      }
      lb[r] = olb.get(); cnt[r] = oc.get(); hk[r] = pk[r]->get(); hs[r] = ps[r]->get();
      const auto keys = tk[r]->get();
      for (int i = 0; i < M; ++i) if (rows[i].seq >= 0) {
        const int vb = table[rows[i].seq * LB + rows[i].pos / B]; if (vb % R != r) continue;
        const size_t at = size_t(vb / R) * B + rows[i].pos % B; const float* want = &tok[rows[i].seq][size_t(rows[i].pos) * D];
        for (int d = 0; d < D; ++d) worst_tok = std::max(worst_tok, double(std::fabs(__half2float(keys[at * D + d]) - want[d]))); }
      for (int a = 0; a < S; ++a) {
        std::vector<int> want; for (int b = 0; b * B < now[a]; ++b) if (table[a * LB + b] % R == r) want.push_back(b);
        bad_owned += cnt[r][a] != int(want.size()) || !std::equal(want.begin(), want.end(), &lb[r][a * LB]);
        for (int p = 0; p < now[a] / P; ++p) {
          const int vb = table[a * LB + p * P / B]; if (vb % R != r) continue;
          const size_t at = size_t(vb / R) * (B / P) + p % (B / P); const float* ref = &pools[a][size_t(p) * D];
          for (int d = 0; d < D; ++d) { const float u = hs[r][at * 2 + d / 64]; worst_pool = std::max(worst_pool, double(std::fabs(hk[r][at * D + d] * u - ref[d]) / u)); } } }
    }
    ST(onecat_attn_pooled_index_select(pairs.p, d_pos.p, out.p, M, R, EACH, P, K, st));
    ST(onecat_attn_recent_positions(d_pos.p, recent.p, M, 512, 512, st));
    const auto got = out.get(), rec = recent.get();
    for (int i = 0; i < M; ++i) {
      const int s = rows[i].seq, p = rows[i].pos, own = p < 0 ? 0 : p / P;
      std::vector<std::pair<unsigned, int>> all; const bool look = M < 64 || i % 97 == 0;
      std::vector<float> qr(H * D); if (look && s >= 0) for (int h = 0; h < H; ++h) { for (int d = 0; d < D; ++d) qr[h * D + d] = __half2float(q[(size_t(i) * H + h) * D + d]); turn(&qr[h * D], &w.cs[size_t(p) * 64]); }
      if (s >= 0) for (int r = 0; r < R; ++r) for (int c = 0; c < cnt[r][s] * (B / P); ++c) {
        const int id = lb[r][s * LB + c / (B / P)] * (B / P) + c % (B / P); if (id >= own) continue;
        const half v = scores[r][size_t(i) * stride + c]; all.push_back({order(v), id});
        if (!look) continue;
        const size_t at = size_t(table[s * LB + id * P / B] / R) * (B / P) + id % (B / P); double sum = 0, size = 0;
        for (int h = 0; h < H; ++h) { double dot = 0; for (int d = 0; d < D; ++d) dot += double(qr[h * D + d]) * hk[r][at * D + d] * hs[r][at * 2 + d / 64]; const double x = std::max(dot, 0.0) * __half2float(hw[size_t(i) * H + h]) * WS; sum += x; size += std::fabs(x); }
        worst_score = std::max(worst_score, std::fabs(sum - __half2float(v)) / (size + 0.01)); }
      if (int(all.size()) != own) ++bad_sel;
      std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.first > b.first; });
      const int n = std::min<int>(own, K / P - 1); cut_rows += own > n;
      std::vector<unsigned> of(own + 1); for (auto& a : all) of[a.second] = a.first;
      const int* o = &got[size_t(i) * K]; std::vector<unsigned> picked; bool good = true;
      for (int j = 0; j < n && good; ++j) { const int t0 = o[j * P]; good = t0 >= 0 && t0 % P == 0 && t0 / P < own && (j == 0 || t0 > o[j * P - P]); for (int m = 1; m < P && good; ++m) good = o[j * P + m] == t0 + m; if (good) picked.push_back(of[t0 / P]); }
      std::sort(picked.rbegin(), picked.rend()); for (int j = 0; j < n && good; ++j) good = picked[j] == all[j].first;
      for (int j = n * P; j < K && good; ++j) { const int t0 = own * P + (j - n * P); good = o[j] == (p >= 0 && j < (n + 1) * P && t0 <= p ? t0 : -1); }
      bad_sel += !good;
      const int from = std::max(0, p - 511); for (int j = 0; j < 512; ++j) bad_recent += rec[size_t(i) * 512 + j] != (p >= 0 && from + j <= p ? from + j : -1);
    }
  }
  check(worst_tok < 4e-3, "token keys, largest difference", worst_tok);
  check(worst_pool < 0.56, "pool keys, largest difference in steps of the scale", worst_pool);
  check(worst_score < 3e-3, "scores, largest relative difference", worst_score);
  check(worst_long < 4e-2 && hidden_seen == 0, "scores of the scorer for long passes against them", worst_long);
  check(bad_owned == 0, "lists of owned blocks", double(bad_owned));
  check(bad_sel == 0 && cut_rows > 800, "selected tokens, wrong rows", double(bad_sel));
  check(bad_few == 0, "rows that read all of their pools, wrong last positions", double(bad_few));
  check(bad_recent == 0, "last positions, wrong entries", double(bad_recent));
  for (int r = 0; r < R; ++r) { delete tk[r]; delete pk[r]; delete ps[r]; }
}

// One rank's launches for `rows` tokens at the end of a context of `ctx`.
void bench(int rows, int ctx) {
  const Weights w; const int LB = ctx / B, stride = ((LB / R + 1) * (B / P) + 63) & ~63;
  std::vector<int> table(LB), t2s(rows, 0), pos(rows), len(1, ctx); for (int i = 0; i < LB; ++i) table[i] = i; for (int i = 0; i < rows; ++i) pos[i] = ctx - rows + i;
  Buf<half> norm(w.norm), value(w.value), gate(w.gate), bias(w.bias), pnorm(w.pnorm), raw(noise(size_t(rows) * D, 2.f, 7)), q(noise(size_t(rows) * H * D, 1.f, 8)), hw(noise(size_t(rows) * H, 1.f, 9)), keys(noise(size_t(LB / R + 1) * B * D, 1.f, 10)), sc(size_t(rows) * stride);
  std::vector<int8_t> rk(size_t(LB / R + 1) * (B / P) * D); std::mt19937 g(5); for (auto& x : rk) x = int8_t(int(g() % 255) - 127);
  Buf<int8_t> pk(rk); Buf<float> ps(std::vector<float>(size_t(LB / R + 1) * (B / P) * 2, 0.01f)), cs(w.cs); Buf<int> bt(table), d_t2s(t2s), d_pos(pos), d_len(len), olb(LB / R + 1), oc(1), last(rows), out(size_t(rows) * K); Buf<uint64_t> pairs(size_t(R) * rows * EACH);
  OnecatPooledIndexKeysDesc k{}; k.k_raw_fp16 = raw.p; k.k_norm_w_fp16 = norm.p; k.value_w_fp16 = value.p; k.gate_w_fp16 = gate.p; k.member_bias_fp16 = bias.p; k.pool_norm_w_fp16 = pnorm.p; k.cos_sin_cache = cs.p; k.token_keys_fp16 = keys.p; k.pool_keys_i8 = pk.p; k.pool_scales_fp32 = ps.p; k.block_table = bt.p; k.token_to_seq = d_t2s.p; k.positions = d_pos.p;
  k.num_tokens = rows; k.dim = D; k.pool = P; k.max_position = POS; k.max_blocks_per_seq = LB; k.block_size = B; k.dcp_size = R; k.norm_eps = EPS;
  OnecatPooledIndexScoreDesc s{}; s.q_fp16 = q.p; s.weights_fp16 = hw.p; s.cos_sin_cache = cs.p; s.pool_keys_i8 = pk.p; s.pool_scales_fp32 = ps.p; s.block_table = bt.p; s.token_to_seq = d_t2s.p; s.positions = d_pos.p; s.seq_lens = d_len.p; s.owned_lb = olb.p; s.owned_counts = oc.p; s.out_scores_fp16 = sc.p; s.out_last_visible = last.p;
  s.num_rows = rows; s.num_seqs = 1; s.heads = H; s.dim = D; s.pool = P; s.max_position = POS; s.max_blocks_per_seq = LB; s.max_owned_blocks = LB / R + 1; s.block_size = B; s.score_stride = stride; s.dcp_size = R; s.weight_scale = WS;
  OnecatMlaTopkLocalDesc t{}; t.scores_fp16 = sc.p; t.token_to_seq = d_t2s.p; t.positions = last.p; t.owned_lb = olb.p; t.owned_counts = oc.p; t.out_pairs_u64 = pairs.p; t.num_rows = rows; t.score_stride = stride; t.max_owned_blocks = LB / R + 1; t.page_size_comp = B / P; t.ratio = P; t.elem_group_size = 1; t.topk = EACH;
  const cudaStream_t c = onecat::detail::unwrap_stream(st); double us[5]; Buf<float> w2(size_t(rows) * H);
  OnecatMlaIndexInt8Desc l{}; l.q_idx_fp16 = q.p; l.k_idx_cache_i8 = pk.p; l.k_idx_scales_fp32 = ps.p; l.q_weights_fp32 = w2.p; l.block_table = bt.p; l.token_to_seq = d_t2s.p; l.positions = last.p; l.out_scores_fp16 = sc.p; l.out_owned_lb = olb.p; l.out_owned_counts = oc.p;
  l.num_seqs = 1; l.num_rows = rows; l.idx_heads = H; l.page_size_comp = B / P; l.max_blocks_per_seq = LB; l.max_owned_blocks = LB / R + 1; l.ratio = P; l.max_comp_len = LB * (B / P); l.score_stride = stride; l.dcp_size = R;
  for (int part = 0; part < 5; ++part) {
    auto go = [&] {
      if (part == 0) ST(onecat_attn_pooled_index_keys(&k, st));
      if (part == 1) ST(onecat_attn_pooled_index_score(&s, st));
      if (part == 2) ST(onecat_attn_mla_index_topk_local(&t, st));
      if (part == 4) { ST(onecat_attn_pooled_index_queries(q.p, hw.p, w2.p, last.p, cs.p, d_pos.p, nullptr, rows, H, P, POS, WS, 0, st)); ST(onecat_attn_mla_index_score_int8_dcp(sess, &l, st)); }
      if (part == 3) ST(onecat_attn_pooled_index_select(pairs.p, d_pos.p, out.p, rows, R, EACH, P, K, st)); };
    const int n = rows > 256 ? 10 : 100; go(); go(); cudaEvent_t a, b; OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); OK(cudaEventRecord(a, c)); for (int i = 0; i < n; ++i) go(); OK(cudaEventRecord(b, c)); OK(cudaEventSynchronize(b)); float ms; OK(cudaEventElapsedTime(&ms, a, b)); us[part] = ms * 1e3 / n; cudaEventDestroy(a); cudaEventDestroy(b); }
  std::printf("rows %4d, context %6d: us keys %.1f, scores %.1f, local top %.1f, choice %.1f; scores of the scorer for long passes %.1f\n", rows, ctx, us[0], us[1], us[2], us[3], us[4]); std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  ST(onecat_session_create(0, &sess)); ST(onecat_stream_create(sess, 0, &st));
  correctness();
  if (argc > 1 && !std::strcmp(argv[1], "--bench")) for (int ctx : {8192, 32768, 131072}) for (int rows : {1, 8, 32, 1024, 4096}) bench(rows, ctx);
  onecat_stream_destroy(st); onecat_session_destroy(sess);
  std::puts(fails ? "FAILED" : "PASSED"); return fails != 0;
}
