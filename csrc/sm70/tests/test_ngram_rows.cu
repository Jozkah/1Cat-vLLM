// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Rows of an n-gram table in BF16 and their gate into the streams, against a reference on the host.
#include "onecat/ops.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int M = 37, HEADS = 16, DIM = 96, S = 4, H = 3072;
constexpr double EPS = 1.1920929e-07;
#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)

template <class T> T* up(const std::vector<T>& v) { T* p; OK(cudaMalloc(&p, v.size() * sizeof(T))); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); OK(cudaDeviceSynchronize()); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
std::vector<float> noise(size_t n, float mean, float scale, unsigned seed) { std::mt19937 g(seed); std::normal_distribution<float> d(mean, scale); std::vector<float> v(n); for (auto& x : v) x = d(g); return v; }
uint16_t bf(float x) { uint32_t u; std::memcpy(&u, &x, 4); return uint16_t(u >> 16); }
float un(uint16_t b) { const uint32_t u = uint32_t(b) << 16; float x; std::memcpy(&x, &u, 4); return x; }

}  // namespace

int main() {
  OnecatSession sess; OnecatStream st; ST(onecat_session_create(0, &sess)); ST(onecat_stream_create(sess, 0, &st)); OK(cudaSetDevice(0));
  std::vector<int> valid(M, 1); valid[0] = valid[20] = 0; int* d_valid = up(valid); int fails = 0;
  {
    const auto x = noise(size_t(M) * HEADS * DIM, 0.f, 0.03f, 1), w = noise(HEADS * DIM, 1.f, 0.3f, 2); std::vector<uint16_t> rows(x.size()); for (size_t i = 0; i < x.size(); ++i) rows[i] = bf(x[i]);
    half* out = up(std::vector<half>(x.size(), __float2half(9.f)));
    ST(onecat_ngram_embed_norm_rows_bf16(up(rows), up(w), d_valid, out, M, HEADS, DIM, st)); const auto got = down(out, x.size()); double worst = 0;
    for (int t = 0; t < M; ++t) for (int h = 0; h < HEADS; ++h) {
      const size_t at = (size_t(t) * HEADS + h) * DIM; double s = 0; for (int d = 0; d < DIM; ++d) s += double(un(rows[at + d])) * un(rows[at + d]);
      for (int d = 0; d < DIM; ++d) worst = std::max(worst, std::fabs(__half2float(got[at + d]) - (valid[t] ? un(rows[at + d]) / std::sqrt(s / DIM + EPS) * w[h * DIM + d] : 0.0))); }
    const bool good = worst < 4e-3; std::printf("%s rows, largest difference %.2e\n", good ? "ok  " : "FAIL", worst); fails += !good;
  }
  {
    const auto kv = noise(size_t(M) * (S + 1) * H, 0.f, 0.7f, 3), kb = noise((S + 1) * H, 0.f, 0.2f, 4), gw = noise(S * H, 1.f, 0.4f, 5), vw = noise(H, 0.1f, 0.05f, 6), off = noise(S * H, 0.f, 0.3f, 7), x = noise(size_t(M) * S * H, 0.f, 1.5f, 8);
    std::vector<half> k(kv.size()); for (size_t i = 0; i < k.size(); ++i) k[i] = __float2half(kv[i]);
    float* d_x = up(x); OnecatNgramGateOffsetsDesc d{}; d.kv_fp16 = up(k); d.kv_bias_fp32 = up(kb); d.gate_w_fp32 = up(gw); d.value_w_fp32 = up(vw); d.offsets_fp32 = up(off); d.valid = d_valid; d.hidden_inout_fp32 = d_x; d.num_tokens = M; d.streams = S; d.hidden = H;
    ST(onecat_ngram_embed_gate_offsets_fp32(&d, st)); const auto got = down(d_x, x.size()); double worst = 0; long moved = 0;
    for (int t = 0; t < M; ++t) for (int s = 0; s < S; ++s) {
      const float* q = &x[(size_t(t) * S + s) * H]; const half* a = &k[size_t(t) * (S + 1) * H]; double qq = 0, kk = 0, vv = 0, dot = 0; std::vector<double> v(H);
      for (int i = 0; i < H; ++i) { const double y = __half2float(a[s * H + i]) + kb[s * H + i]; v[i] = __half2float(a[S * H + i]) + kb[S * H + i]; qq += double(q[i]) * q[i]; kk += y * y; vv += v[i] * v[i]; dot += double(q[i]) * gw[s * H + i] * y; }
      dot *= 1 / std::sqrt(qq / H + EPS) / std::sqrt(kk / H + EPS) / std::sqrt(double(H)); const double e = std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6)), dot), g = 1 / (1 + std::exp(-e));
      for (int i = 0; i < H; ++i) { const double want = q[i] + (valid[t] ? v[i] / std::sqrt(vv / H + EPS) * vw[i] * (g + off[s * H + i]) : 0.0), have = got[(size_t(t) * S + s) * H + i]; worst = std::max(worst, std::fabs(want - have)); moved += have != q[i]; } }
    const bool good = worst < 1e-5 && moved > long(M - 3) * S * H; std::printf("%s gate, largest difference %.2e\n", good ? "ok  " : "FAIL", worst); fails += !good;
  }
  std::puts(fails ? "FAILED" : "PASSED"); return fails != 0;
}
