// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_attn_head_values_gated_fp16 against a reference on the host in FP64, nothing written outside of the
// output, and its time beside the two launches that it stands for.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)
OnecatSession sess;
OnecatStream st;

std::vector<half> noise(size_t n, float scale, unsigned seed) { std::mt19937 g(seed); std::normal_distribution<float> d(0.f, scale); std::vector<half> v(n); for (auto& x : v) x = __float2half(d(g)); return v; }
template <class T> T* up(const std::vector<T>& v) { T* p; OK(cudaMalloc(&p, v.size() * sizeof(T))); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); OK(cudaDeviceSynchronize()); return p; }

int run(int rows, int heads, int width, int cols) {
  constexpr int kGuard = 64;
  const auto x = noise(size_t(rows) * heads * cols, 1.f, 1), w = noise(size_t(heads) * width * cols, 0.05f, 2), g = noise(size_t(rows) * heads * width, 2.f, 3);
  const size_t n = g.size();
  half *dx = up(x), *dw = up(w), *dg = up(g), *out = up(std::vector<half>(n + 2 * kGuard, __float2half(7.f)));
  ST(onecat_attn_head_values_gated_fp16(dx, dw, dg, out + kGuard, rows, heads, width, cols, st));
  OK(cudaDeviceSynchronize());
  std::vector<half> got(n + 2 * kGuard);
  OK(cudaMemcpy(got.data(), out, got.size() * 2, cudaMemcpyDeviceToHost));
  double worst = 0;
  bool good = true;
  for (int i = 0; i < kGuard; ++i) good = good && __half2float(got[i]) == 7.f && __half2float(got[kGuard + n + i]) == 7.f;
  for (int t = 0; t < rows; ++t) for (int h = 0; h < heads; ++h) for (int o = 0; o < width; ++o) {
    double sum = 0, size = 0;
    for (int k = 0; k < cols; ++k) { const double p = double(__half2float(x[(size_t(t) * heads + h) * cols + k])) * __half2float(w[(size_t(h) * width + o) * cols + k]); sum += p; size += std::fabs(p); }
    const size_t at = (size_t(t) * heads + h) * width + o;
    const double open = 1 / (1 + std::exp(-double(__half2float(g[at])))), want = sum * open, off = std::fabs(want - __half2float(got[kGuard + at]));
    worst = std::max(worst, off / (std::fabs(want) * 5e-4 + size * open * 1e-6 + 1e-6));
  }
  good = good && worst <= 1.05;
  std::printf("%s %2d rows, %d heads of [%d, %d]: worst error %.2f of what is allowed\n", good ? "ok  " : "FAIL", rows, heads, width, cols, worst);
  // Times, as graphs replay them: one launch after the other over 40 layers' weights.
  const cudaStream_t cs = onecat::detail::unwrap_stream(st);
  half* many = nullptr;
  OK(cudaMalloc(&many, w.size() * 2 * 40));
  OK(cudaMemset(many, 0, w.size() * 2 * 40));
  double us[2];
  for (int way : {0, 1}) {
    const auto one = [&](int i) {
      const half* weight = many + w.size() * (i % 40);
      if (way == 1) { ST(onecat_attn_head_values_gated_fp16(dx, weight, dg, out + kGuard, rows, heads, width, cols, st)); return; }
      OnecatGemmFp16StridedBatchedDesc d{};
      d.a = dx; d.b = weight; d.c = out + kGuard; d.stride_a = cols; d.stride_b = int64_t(width) * cols; d.stride_c = width; d.m = rows; d.n = width; d.k = cols; d.lda = heads * cols; d.ldb = cols; d.ldc = heads * width; d.batch_count = heads; d.alpha = 1.f;
      ST(onecat_gemm_fp16_strided_batched(sess, &d, st));
      ST(onecat_sigmoid_mul_fp16(out + kGuard, dg, out + kGuard, int64_t(rows) * heads * width, st));
    };
    one(0);
    cudaGraph_t graph; cudaGraphExec_t exec;
    OK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal)); for (int i = 0; i < 80; ++i) one(i); OK(cudaStreamEndCapture(cs, &graph)); OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    us[way] = 1e9;
    for (int r = 0; r < 6; ++r) { cudaEvent_t a, b; OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); OK(cudaEventRecord(a, cs)); OK(cudaGraphLaunch(exec, cs)); OK(cudaEventRecord(b, cs)); OK(cudaEventSynchronize(b)); float ms; OK(cudaEventElapsedTime(&ms, a, b)); if (r > 0) us[way] = std::min(us[way], ms * 1e3 / 80); }
    OK(cudaGraphExecDestroy(exec)); OK(cudaGraphDestroy(graph));
  }
  std::printf("       %.1f us in two launches, %.1f us in one\n", us[0], us[1]);
  std::fflush(stdout);
  for (void* p : {(void*)dx, (void*)dw, (void*)dg, (void*)out, (void*)many}) OK(cudaFree(p));
  return !good;
}

}  // namespace

int main() {
  ST(onecat_session_create(0, &sess)); ST(onecat_stream_create(sess, 0, &st)); OK(cudaSetDevice(0));
  int bad = 0;
  for (int heads : {16, 8}) for (int rows : {1, 4, 5, 8, 9, 16, 24, 32}) bad += run(rows, heads, 256, 512);
  bad += run(3, 2, 32, 64) + run(7, 3, 96, 192);
  if (onecat_attn_head_values_gated_fp16(&bad, &bad, &bad, &bad, 33, 1, 32, 64, st) != ONECAT_ERR_INVALID_ARG) ++bad, std::puts("FAIL 33 rows must be refused");
  std::puts(bad ? "FAILED" : "PASSED");
  return bad != 0;
}
