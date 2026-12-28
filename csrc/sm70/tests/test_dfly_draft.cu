// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// A DFly drafter's block input, the pair that a position's correction reads, and the correction itself,
// against a reference on the host.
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

constexpr int H = 3072, W = 7, INNER = 768, RANK = 128, LD = 3072;
constexpr double EPS = 1e-5;
int fails = 0;
#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)

template <class T> T* up(const std::vector<T>& v) { T* p; OK(cudaMalloc(&p, v.size() * sizeof(T))); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); OK(cudaDeviceSynchronize()); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); OK(cudaDeviceSynchronize()); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
std::vector<half> noise(size_t n, float mean, float scale, unsigned seed) { std::mt19937 g(seed); std::normal_distribution<float> d(mean, scale); std::vector<half> v(n); for (auto& x : v) x = __float2half(d(g)); return v; }
void judge(const char* what, int n, double off, double most) { const bool good = off < most; std::printf("%s %s, %d sequences: off by %.2e\n", good ? "ok  " : "FAIL", what, n, off); fails += !good; }

template <class F> void timed(const char* what, int n, OnecatStream st, const F& f) {
  const cudaStream_t cs = onecat::detail::unwrap_stream(st); cudaEvent_t a, b; OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); for (int i = 0; i < 5; ++i) f();
  OK(cudaEventRecord(a, cs)); for (int i = 0; i < 200; ++i) f(); OK(cudaEventRecord(b, cs)); OK(cudaEventSynchronize(b)); float ms; OK(cudaEventElapsedTime(&ms, a, b)); std::printf("time %s, %d sequences: %.1f us\n", what, n, ms * 1e3 / 200); }

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && !std::strcmp(argv[1], "--bench");
  OnecatSession sess; OnecatStream st; ST(onecat_session_create(0, &sess)); ST(onecat_stream_create(sess, 0, &st)); OK(cudaSetDevice(0));
  for (int n : {1, 3, 8}) {
    const auto emb = noise(size_t(n) * W * H, 0.f, 1.f, 1), fused = noise(size_t(n) * H, 0.f, 0.5f, 3);
    std::vector<float> gates(3 * H); { std::mt19937 g(4); std::normal_distribution<float> d(0.3f, 0.2f); for (auto& x : gates) x = d(g); }
    {
      OnecatDflyBlockDesc d{}; const size_t all = size_t(n) * W * H; half* out = up(std::vector<half>(all)); double off = 0;
      d.emb_fp16 = up(emb); d.fused_fp16 = up(fused); d.gates_fp32 = up(gates); d.out_fp16 = out; d.num_seqs = n; d.width = W; d.fused_slots = 3; d.hidden_size = H;
      ST(onecat_dfly_block_fp16(&d, st)); const auto got = down(out, all);
      for (int s = 0; s < n; ++s) for (int j = 0; j < W; ++j) for (int i = 0; i < H; ++i) {
        const double want = __half2float(emb[(size_t(s) * W + j) * H + i]) + (j < 3 ? double(__half2float(fused[size_t(s) * H + i])) * gates[j * H + i] : 0.0);
        off = std::max(off, std::fabs(want - __half2float(got[(size_t(s) * W + j) * H + i]))); }
      judge("block input", n, off, 2e-3);
    }
    {
      const auto a = noise(size_t(n) * W * H, 0.1f, 2.f, 5), b = noise(size_t(n) * H, 0.f, 0.02f, 6), wa = noise(H, 1.f, 0.2f, 7), wb = noise(H, 1.f, 0.2f, 8);
      const int j = 4; OnecatDflyPairDesc d{}; half* out = up(std::vector<half>(size_t(n) * 2 * H)); double off = 0;
      d.a_fp16 = up(a) + size_t(j) * H; d.a_norm_fp16 = up(wa); d.b_fp16 = up(b); d.b_norm_fp16 = up(wb); d.out_fp16 = out; d.num_seqs = n; d.a_row_stride = W; d.hidden_size = H; d.eps = float(EPS);
      ST(onecat_dfly_pair_fp16(&d, st)); const auto got = down(out, size_t(n) * 2 * H);
      for (int s = 0; s < n; ++s) for (int side = 0; side < 2; ++side) {
        const half* x = side ? &b[size_t(s) * H] : &a[(size_t(s) * W + j) * H]; double q = 0; for (int i = 0; i < H; ++i) q += double(__half2float(x[i])) * __half2float(x[i]);
        for (int i = 0; i < H; ++i) off = std::max(off, std::fabs(__half2float(x[i]) / std::sqrt(q / H + EPS) * __half2float((side ? wb : wa)[i]) - __half2float(got[(size_t(s) * 2 + side) * H + i]))); }
      judge("pair", n, off, 5e-3);
    }
    {
      const auto gate_up = noise(size_t(n) * 2 * INNER, 0.f, 1.5f, 9), w = noise(size_t(RANK) * LD, 0.f, 0.05f, 10); const float scale = 0.7f;
      OnecatDflyDeltaDesc d{}; half* out = up(std::vector<half>(size_t(n) * RANK)); double off = 0;
      d.gate_up_fp16 = up(gate_up); d.down_fp16 = up(w) + INNER; d.out_fp16 = out; d.num_seqs = n; d.inner_size = INNER; d.rank_dim = RANK; d.down_stride = LD; d.scale = scale;
      ST(onecat_dfly_delta_fp16(&d, st)); const auto got = down(out, size_t(n) * RANK);
      for (int s = 0; s < n; ++s) for (int r = 0; r < RANK; ++r) {
        double sum = 0; for (int i = 0; i < INNER; ++i) { const double g = __half2float(gate_up[(size_t(s) * 2) * INNER + i]); sum += g / (1 + std::exp(-g)) * __half2float(gate_up[(size_t(s) * 2 + 1) * INNER + i]) * __half2float(w[size_t(r) * LD + INNER + i]); }
        off = std::max(off, std::fabs(sum * scale - __half2float(got[size_t(s) * RANK + r]))); }
      judge("correction", n, off, 3e-3);
      // With the part that is known beforehand, from the third of W rows of every sequence.
      const auto known = noise(size_t(n) * W * 2 * INNER, 0.f, 0.8f, 15); d.plus_fp16 = up(known) + size_t(2) * 2 * INNER; d.plus_stride = W; off = 0;
      ST(onecat_dfly_delta_fp16(&d, st)); const auto both = down(out, size_t(n) * RANK);
      for (int s = 0; s < n; ++s) for (int r = 0; r < RANK; ++r) {
        double sum = 0; const auto in = [&](int side, int i) { return double(__half2float(gate_up[(size_t(s) * 2 + side) * INNER + i])) + __half2float(known[((size_t(s) * W + 2) * 2 + side) * INNER + i]); };
        for (int i = 0; i < INNER; ++i) sum += in(0, i) / (1 + std::exp(-in(0, i))) * in(1, i) * __half2float(w[size_t(r) * LD + INNER + i]);
        off = std::max(off, std::fabs(sum * scale - __half2float(both[size_t(s) * RANK + r]))); }
      judge("correction of two parts", n, off, 3e-3);
      if (bench) timed("correction", n, st, [&] { ST(onecat_dfly_delta_fp16(&d, st)); });
    }
    {
      const auto h = noise(size_t(n) * W * H, 0.f, 0.3f, 16), delta = noise(size_t(n) * (W - 1) * RANK, 0.f, 1.f, 17), w = noise(H + RANK, 0.f, 0.05f, 18); float* out = up(std::vector<float>(size_t(n) * (W - 1))); double off = 0; const float bias = 0.4f;
      ST(onecat_dfly_confidence_fp16(up(h), up(delta), up(w), bias, out, n, W - 1, W, H, RANK, st)); const auto got = down(out, size_t(n) * (W - 1));
      for (int s = 0; s < n; ++s) for (int j = 0; j < W - 1; ++j) { double sum = bias; for (int i = 0; i < H; ++i) sum += double(__half2float(h[(size_t(s) * W + j) * H + i])) * __half2float(w[i]); for (int i = 0; i < RANK; ++i) sum += double(__half2float(delta[(size_t(j) * n + s) * RANK + i])) * __half2float(w[H + i]); off = std::max(off, std::fabs(1 / (1 + std::exp(-sum)) - got[size_t(j) * n + s])); }
      judge("confidence", n, off, 1e-5);
    }
    for (int rank : {RANK, 24, 256}) {
      const int vocab = 30208, valid = 30001, first = 60416; const auto base = noise(size_t(n) * 2 * vocab, 0.f, 2.f, 11), w = noise(size_t(vocab) * rank, 0.f, 0.08f, 12), lat = noise(size_t(n) * rank, 0.f, 1.f, 13);
      std::vector<float> bias(vocab); { std::mt19937 g(14); std::normal_distribution<float> d(0.f, 0.3f); for (auto& x : bias) x = d(g); }
      OnecatSpecRnnMarkovDesc d{}; float* vals = up(std::vector<float>(n)); int* ids = up(std::vector<int>(n)); const size_t room = 1 << 20; char* ws = up(std::vector<char>(room));
      d.latent_out_fp16 = up(lat); d.base_logits = up(base); d.fold_weight_fp16 = up(w); d.fold_bias_fp32 = up(bias); d.out_max_vals = vals; d.out_max_ids = ids; d.workspace = ws; d.workspace_bytes = room;
      d.num_seqs = n; d.rank_dim = rank; d.local_vocab_size = vocab; d.vocab_offset = first; d.unpadded_vocab_size = first + valid; d.base_row_stride = 2 * vocab;
      ST(onecat_spec_markov_vocab_argmax(&d, st)); const auto gv = down(vals, n); const auto gi = down(ids, n); double off = 0;
      for (int s = 0; s < n; ++s) { double best = -1e30; int at = -1; for (int v = 0; v < valid; ++v) { double sum = __half2float(base[size_t(s) * 2 * vocab + v]) + bias[v]; for (int r = 0; r < rank; ++r) sum += double(__half2float(w[size_t(v) * rank + r])) * __half2float(lat[size_t(s) * rank + r]); if (sum > best) { best = sum; at = v; } } off = std::max(off, std::fabs(best - gv[s])); if (gi[s] != first + at) off = 1; }
      judge("best corrected token", n, off, 1e-4);
      if (bench && rank == RANK) timed("best corrected token", n, st, [&] { ST(onecat_spec_markov_vocab_argmax(&d, st)); });
    }
    {
      const int topk = 2048, places = 11; std::vector<int> picks(size_t(places) * topk), slots(n), pos(size_t(n) * W); for (size_t i = 0; i < picks.size(); ++i) picks[i] = int(i * 7 % 100003);
      for (int s = 0; s < n; ++s) { slots[s] = (s * 5 + 3) % places; for (int j = 0; j < W; ++j) pos[size_t(s) * W + j] = 5000 + 100 * s + j; }
      int* out = up(std::vector<int>(size_t(n) * W * topk, 9)); ST(onecat_attn_draft_lists(up(picks), up(slots), up(pos), out, n, W, topk, st)); const auto got = down(out, size_t(n) * W * topk); long wrong = 0;
      for (int s = 0; s < n; ++s) for (int j = 0; j < W; ++j) for (int i = 0; i < topk; ++i) {
        const int own = i - (topk - W), want = own < 0 ? picks[size_t(slots[s]) * topk + i] : own <= j ? pos[size_t(s) * W + own] : -1; wrong += got[(size_t(s) * W + j) * topk + i] != want; }
      judge("lists, wrong places", n, double(wrong), 0.5);
    }
  }
  std::puts(fails ? "FAILED" : "PASSED"); return fails != 0;
}
