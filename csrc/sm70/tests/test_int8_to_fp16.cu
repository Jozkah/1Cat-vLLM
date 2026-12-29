// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_int8_qpn8_to_fp16: every number is its code times its scale at the place where the packer put it, close
// to the number that was packed, and nothing is written outside of the matrix. Then the time of long products.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <utility>
#include <vector>

namespace {

#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)
OnecatSession sess;
OnecatStream st;
cudaStream_t cs;

template <class T> T* dev(size_t n, int byte = 0) { T* p; OK(cudaMalloc(&p, n * sizeof(T))); OK(cudaMemset(p, byte, n * sizeof(T))); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); OK(cudaDeviceSynchronize()); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }

int run(int n, int k) {
  constexpr size_t kGuard = 64;
  const size_t all = size_t(n) * k;
  std::mt19937 g(n + k);
  std::normal_distribution<float> d(0.f, 0.02f);
  std::vector<half> w(all);
  for (size_t i = 0; i < all; ++i) w[i] = __float2half(d(g) * (i % 977 == 0 ? 30.f : 1.f));
  half* dw = dev<half>(all);
  OK(cudaMemcpy(dw, w.data(), all * 2, cudaMemcpyHostToDevice));
  uint8_t* codes = dev<uint8_t>(all);
  half *scales = dev<half>(all / 128), *out = dev<half>(all + 2 * kGuard, 0x55);
  const void* from[1] = {dw};
  ST(onecat_int8_qpn8_quant_pack_fp16(from, &n, 1, codes, scales, k, st));
  ST(onecat_int8_qpn8_to_fp16(codes, scales, out + kGuard, n, k, st));
  const auto c = down(codes, all);
  const auto s = down(scales, all / 128), got = down(out, all + 2 * kGuard);
  size_t wrong = 0, far = 0, outside = 0;
  for (size_t i = 0; i < kGuard; ++i) outside += __half_as_ushort(got[i]) != 0x5555 || __half_as_ushort(got[kGuard + all + i]) != 0x5555;
  for (int r = 0; r < n; ++r) for (int col = 0; col < k; ++col) {
    const int in = r & 31, lane = (in & 3) | (((in >> 3) & 3) << 2) | (((in >> 2) & 1) << 4), l = col & 15;
    const size_t at = ((size_t(r >> 5) * (k >> 4) + (col >> 4)) * 32 + lane) * 16 + (l & 8) + ((l & 7) >> 1) + ((l & 1) << 2);
    const float scale = __half2float(s[size_t(col >> 7) * n + r]) / 128.f, is = __half2float(got[kGuard + size_t(r) * k + col]);
    wrong += is != __half2float(__float2half_rn((int(c[at]) - 128) * scale));
    // Half a step, and what FP16 rounds of the scale and of the product: 2^-11 of up to 127 steps each.
    far += std::fabs(is - __half2float(w[size_t(r) * k + col])) > (0.5f + 2 * 127.f / 2048) * scale;
  }
  const bool good = wrong + far + outside == 0;
  std::printf("%s [%4d, %4d]: %zu wrong, %zu far from what was packed, %zu written outside\n", good ? "ok  " : "FAIL", n, k, wrong, far, outside);
  OK(cudaFree(dw)); OK(cudaFree(codes)); OK(cudaFree(scales)); OK(cudaFree(out));
  return good ? 0 : 1;
}

double timed(const std::function<void()>& f) {
  f();
  OK(cudaStreamSynchronize(cs));
  double best = 1e9;
  for (int r = 0; r < 4; ++r) {
    cudaEvent_t a, b;
    OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); OK(cudaEventRecord(a, cs));
    for (int i = 0; i < 4; ++i) f();
    OK(cudaEventRecord(b, cs)); OK(cudaEventSynchronize(b));
    float ms;
    OK(cudaEventElapsedTime(&ms, a, b));
    best = std::min(best, ms * 250.0);
  }
  return best;
}

void times(int n, int k) {
  const size_t all = size_t(n) * k;
  uint8_t* codes = dev<uint8_t>(all, 0x80);
  half *scales = dev<half>(all / 128), *w = dev<half>(all), *a = dev<half>(size_t(4096) * k), *c = dev<half>(size_t(4096) * n);
  const auto wide = [&] { ST(onecat_int8_qpn8_to_fp16(codes, scales, w, n, k, st)); };
  std::printf("[%4d, %4d]: written out in %3.0f us", n, k, timed(wide));
  for (int m : {512, 1024, 2048, 4096}) {
    const double both = timed([&] { wide(); OnecatGemmFp16Desc d{}; d.a = a; d.b = w; d.c = c; d.m = m; d.n = n; d.k = k; d.alpha = 1.f; d.accumulate_fp32 = true; ST(onecat_gemm_fp16(sess, &d, st)); });
    const double before = timed([&] { for (int i = 0; i < m; i += 512) { OnecatGemmInt8Qpn8Desc d{}; void* o[1] = {c + size_t(i) * n}; int ns[1] = {n}; d.a = a + size_t(i) * k; d.codes = codes; d.scales_f16 = scales; d.outputs = o; d.n_list = ns; d.num_outs = 1; d.m = 512; d.k = k; d.alpha = 1.f; ST(onecat_gemm_int8_qpn8_sm70(&d, st)); } });
    std::printf(" | %4d rows %4.0f us, in INT8 %4.0f", m, both, before);
  }
  std::printf("\n");
  OK(cudaFree(codes)); OK(cudaFree(scales)); OK(cudaFree(w)); OK(cudaFree(a)); OK(cudaFree(c));
}

}  // namespace

int main() {
  ST(onecat_session_create(0, &sess));
  ST(onecat_stream_create(sess, 0, &st));
  OK(cudaSetDevice(0));
  cs = onecat::detail::unwrap_stream(st);
  int bad = 0;
  for (auto [n, k] : std::vector<std::pair<int, int>>{{32, 128}, {64, 384}, {576, 3072}, {3072, 2048}, {9216, 1024}}) bad += run(n, k);
  half byte{};
  if (onecat_int8_qpn8_to_fp16(&byte, &byte, &byte, 48, 128, st) != ONECAT_ERR_INVALID_ARG) { std::printf("FAIL: took 48 rows\n"); ++bad; }
  for (auto [n, k] : std::vector<std::pair<int, int>>{{1024, 3072}, {576, 3072}, {4096, 3072}, {9216, 1024}, {3072, 4096}, {1536, 3072}, {768, 3072}, {3072, 384}}) times(n, k);
  std::printf(bad ? "%d FAILED\n" : "all passed\n", bad);
  return bad ? 1 : 0;
}
