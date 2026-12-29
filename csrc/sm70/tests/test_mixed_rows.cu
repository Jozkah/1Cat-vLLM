// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// onecat_gemm_mixed_rows against a CPU FP64 reference: INT8 and FP16 matrices in one launch, a gate over
// what it gates, matrices side by side, FP32 outputs, every number of tokens and of warps, and nothing
// written outside the outputs. With --bench: microseconds of the products of Hy4.1's short steps.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0, g_checks = 0;
#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond) && ++g_failures <= 20) {                                       \
      std::fprintf(stderr, "[FAIL] line %d: ", __LINE__);                      \
      std::fprintf(stderr, __VA_ARGS__);                                       \
      std::fprintf(stderr, "\n");                                              \
    }                                                                          \
  } while (0)

constexpr int kGuard = 64;  // elements before and after every output
constexpr unsigned char kFill = 0x5a;
std::vector<void*> g_held;
cudaStream_t g_cs;

char* put(const void* src, size_t bytes) {
  void* p = nullptr;
  CHECK(cudaMalloc(&p, bytes) == cudaSuccess, "cudaMalloc %zu", bytes);
  g_held.push_back(p);
  if (src != nullptr) {
    cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, g_cs);
  } else {
    cudaMemsetAsync(p, kFill, bytes, g_cs);
  }
  cudaStreamSynchronize(g_cs);
  return static_cast<char*>(p);
}

template <class T>
std::vector<T> get(const void* p, size_t n) {
  std::vector<T> v(n);
  cudaMemcpyAsync(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, g_cs);
  cudaStreamSynchronize(g_cs);
  return v;
}

// A matrix on the device, and as the kernel is to read it.
struct Matrix {
  const void* w = nullptr;
  const void* scale = nullptr;
  std::vector<double> v;
};

Matrix make(int rows, int cols, bool int8, std::mt19937& rng, OnecatStream st) {
  std::normal_distribution<float> nd(0.0f, 0.05f);
  std::vector<half> h(size_t(rows) * cols);
  for (auto& x : h) x = __float2half_rn(nd(rng));
  Matrix m;
  m.v.resize(h.size());
  char* fp16 = put(h.data(), h.size() * 2);
  if (!int8) {
    for (size_t i = 0; i < h.size(); ++i) m.v[i] = __half2float(h[i]);
    m.w = fp16;
    return m;
  }
  const int groups = cols / 128;
  char *codes = put(nullptr, h.size()), *scales = put(nullptr, size_t(groups) * rows * 2);
  const void* srcs[1] = {fp16};
  const int32_t n[1] = {rows};
  CHECK(onecat_int8_qpn8_quant_pack_fp16(srcs, n, 1, codes, scales, cols, st) == ONECAT_OK, "%s", onecat_last_error());
  const auto c = get<uint8_t>(codes, h.size());
  const auto s = get<half>(scales, size_t(groups) * rows);
  for (int r = 0; r < rows; ++r) {
    const int q = r & 31, lane = (q & 3) | (((q >> 3) & 3) << 2) | (((q >> 2) & 1) << 4);
    for (int k = 0; k < cols; ++k) {
      const int place = (k & 8) + ((k & 7) >> 1) + ((k & 1) << 2);
      const size_t at = ((size_t(r / 32) * (cols / 16) + k / 16) * 32 + lane) * 16 + place;
      m.v[size_t(r) * cols + k] = (double(c[at]) - 128.0) / 128.0 * __half2float(s[size_t(k / 128) * rows + r]);
    }
  }
  m.w = codes;
  m.scale = scales;
  return m;
}

struct Case {
  const char* name;
  int k0, k1;  // k1 > 0: matrices side by side
  struct { int rows; bool int8, gated, fp32; } parts[5];
  int n;
};

void run(const Case& c, OnecatStream st, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  constexpr int kM = 32;
  auto input = [&](int cols) {
    std::vector<half> v(size_t(kM) * cols);
    for (auto& x : v) x = __float2half_rn(nd(rng));
    return v;
  };
  const std::vector<half> a = input(c.k0), a1 = input(std::max(c.k1, 1));
  OnecatGemmMixedRowsDesc d{};
  d.a = put(a.data(), a.size() * 2);
  d.a1 = c.k1 > 0 ? put(a1.data(), a1.size() * 2) : nullptr;
  d.k = c.k0 + c.k1;
  d.k0 = c.k1 > 0 ? c.k0 : 0;
  d.num_parts = c.n;
  std::vector<std::vector<double>> want(c.n), size(c.n);
  std::vector<char*> outs(c.n);
  std::vector<size_t> bytes(c.n);
  for (int i = 0; i < c.n; ++i) {
    const auto& p = c.parts[i];
    const Matrix w = make(p.rows, c.k0, p.int8, rng, st);
    const Matrix w1 = c.k1 > 0 ? make(p.rows, c.k1, p.int8, rng, st) : Matrix{};
    d.weights[i] = w.w; d.scales[i] = w.scale; d.weights1[i] = w1.w; d.scales1[i] = w1.scale;
    d.rows[i] = p.rows;
    d.gated |= int(p.gated) << i;
    d.out_fp32 |= int(p.fp32) << i;
    want[i].resize(size_t(kM) * p.rows);
    size[i].resize(size_t(kM) * p.rows);
    for (int t = 0; t < kM; ++t) {
      for (int r = 0; r < p.rows; ++r) {
        double sum = 0, mag = 0;
        for (int k = 0; k < c.k0; ++k) { const double x = double(__half2float(a[size_t(t) * c.k0 + k])) * w.v[size_t(r) * c.k0 + k]; sum += x; mag += std::abs(x); }
        for (int k = 0; k < c.k1; ++k) { const double x = double(__half2float(a1[size_t(t) * c.k1 + k])) * w1.v[size_t(r) * c.k1 + k]; sum += x; mag += std::abs(x); }
        want[i][size_t(t) * p.rows + r] = sum;
        size[i][size_t(t) * p.rows + r] = mag;
      }
    }
    bytes[i] = (size_t(kM) * p.rows + 2 * kGuard) * 4;
    outs[i] = put(nullptr, bytes[i]);
    d.outputs[i] = outs[i] + kGuard * 4;
  }
  for (int m : {1, 2, 5, 8, 9, 16, 17, 32}) {
    d.m = m;
    for (int warps : {0, 4, 8, 12}) {
      if (m > 8 && warps > 4) continue;
      d.warps = warps;
      for (int i = 0; i < c.n; ++i) cudaMemsetAsync(outs[i], kFill, bytes[i], g_cs);
      CHECK(onecat_gemm_mixed_rows(&d, st) == ONECAT_OK, "%s m=%d: %s", c.name, m, onecat_last_error());
      for (int i = 0; i < c.n; ++i) {
        const auto& p = c.parts[i];
        const int width = p.gated ? p.rows / 2 : p.rows;
        const size_t elem = p.fp32 ? 4 : 2, first = kGuard * 4, last = first + size_t(m) * width * elem;
        const auto got = get<unsigned char>(outs[i], bytes[i]);
        const bool clean = std::all_of(got.begin(), got.begin() + first, [](unsigned char b) { return b == kFill; }) &&
                           std::all_of(got.begin() + last, got.end(), [](unsigned char b) { return b == kFill; });
        CHECK(clean, "%s m=%d warps=%d: output %d was written outside", c.name, m, warps, i);
        for (int t = 0; t < m; ++t) {
          for (int r = 0; r < width; ++r) {
            const size_t at = size_t(t) * p.rows + r;
            double value = want[i][at], allowed = size[i][at] * 1e-6 + 1e-7;
            if (p.gated) {
              const double up = want[i][at + width], s = 1.0 / (1.0 + std::exp(-value));
              allowed = allowed * 1.1 * std::abs(up) + (size[i][at + width] * 1e-6 + 1e-7) * std::abs(value) + 1e-7;
              value = value * s * up;
            }
            double g;
            if (p.fp32) {
              float f; std::memcpy(&f, &got[first + (size_t(t) * width + r) * 4], 4); g = f;
            } else {
              half h; std::memcpy(&h, &got[first + (size_t(t) * width + r) * 2], 2); g = __half2float(h);
            }
            allowed += std::abs(value) * (p.fp32 ? 1e-6 : 5e-4) + 6e-8;
            CHECK(std::abs(g - value) <= allowed, "%s m=%d warps=%d output %d token %d row %d: %.8g, expected %.8g (+- %.2g)", c.name, m, warps, i, t, r, g, value, allowed);
          }
        }
      }
    }
  }
  std::printf("%-44s ok\n", c.name);
  std::fflush(stdout);
  for (void* p : g_held) cudaFree(p);
  g_held.clear();
}

void refuses(OnecatStream st) {
  char* mem = put(nullptr, 1 << 20);
  OnecatGemmMixedRowsDesc good{};
  good.a = mem; good.weights[0] = mem + (1 << 18); good.scales[0] = mem + (1 << 17); good.outputs[0] = mem + (1 << 19);
  good.rows[0] = 32; good.num_parts = 1; good.m = 4; good.k = 128;
  CHECK(onecat_gemm_mixed_rows(&good, st) == ONECAT_OK, "%s", onecat_last_error());
  auto bad = [&](const char* what, auto&& change) {
    OnecatGemmMixedRowsDesc d = good;
    change(d);
    CHECK(onecat_gemm_mixed_rows(&d, st) == ONECAT_ERR_INVALID_ARG, "%s must be refused", what);
  };
  bad("33 tokens", [](auto& d) { d.m = 33; });
  bad("no input", [](auto& d) { d.a = nullptr; });
  bad("an input off by one element", [&](auto& d) { d.a = mem + 2; });
  bad("no matrix", [](auto& d) { d.num_parts = 0; });
  bad("six matrices", [](auto& d) { d.num_parts = 6; });
  bad("no weight", [](auto& d) { d.weights[0] = nullptr; });
  bad("no output", [](auto& d) { d.outputs[0] = nullptr; });
  bad("48 rows of INT8", [](auto& d) { d.rows[0] = 48; });
  bad("192 columns of INT8", [](auto& d) { d.k = 192; });
  bad("96 columns of FP16", [](auto& d) { d.scales[0] = nullptr; d.k = 96; });
  bad("a gate in FP16", [](auto& d) { d.scales[0] = nullptr; d.gated = 1; });
  bad("a second input without a matrix", [&](auto& d) { d.a1 = mem; d.k = 256; d.k0 = 128; });
  bad("a matrix beside without an input", [&](auto& d) { d.weights1[0] = mem; });
  bad("one in INT8 beside one in FP16", [&](auto& d) { d.a1 = mem; d.k = 256; d.k0 = 128; d.weights1[0] = mem; });
  bad("nothing beside", [&](auto& d) { d.a1 = mem; d.k0 = 128; d.weights1[0] = d.scales1[0] = mem; });
  bad("5 warps", [](auto& d) { d.warps = 5; });
  bad("8 warps for 9 tokens", [](auto& d) { d.warps = 8; d.m = 9; });
}

// Microseconds of a launch in a recorded graph, every one over weights that no cache holds.
double timed(const std::function<bool(int)>& f) {
  constexpr int kLaunches = 96;
  if (!f(0)) return -1.0;
  cudaStreamBeginCapture(g_cs, cudaStreamCaptureModeGlobal);
  for (int i = 0; i < kLaunches; ++i) f(i % 12);
  cudaGraph_t g; cudaGraphExec_t x;
  cudaStreamEndCapture(g_cs, &g);
  cudaGraphInstantiate(&x, g, nullptr, nullptr, 0);
  double best = 1e9;
  for (int r = 0; r < 8; ++r) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, g_cs); cudaGraphLaunch(x, g_cs); cudaEventRecord(b, g_cs);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    if (r > 1) best = std::min(best, ms * 1e3 / kLaunches);
    cudaEventDestroy(a); cudaEventDestroy(b);
  }
  cudaGraphExecDestroy(x); cudaGraphDestroy(g);
  return best;
}

void bench(OnecatStream st) {
  struct Shape { const char* name; int k0, k1; struct { int rows; bool int8, gated; } p[5]; int n; };
  const Shape shapes[] = {
      {"experts in: router FP16, down, shared gated", 3072, 0, {{512, false, false}, {1536, true, false}, {768, true, true}}, 3},
      {"experts in, router in INT8", 3072, 0, {{512, true, false}, {1536, true, false}, {768, true, true}}, 3},
      {"experts out: up beside shared", 1536, 384, {{3072, true, false}}, 1},
      {"window in: q_a, kv_a, gate", 3072, 0, {{1024, true, false}, {576, true, false}, {4096, true, false}}, 3},
      {"sparse in: q_a, kv_a, gate, 144 in FP16", 3072, 0, {{1024, true, false}, {576, true, false}, {2048, true, false}, {128, false, false}, {16, false, false}}, 5},
      {"q_b, window", 1024, 0, {{4096, true, false}}, 1},
      {"q_b and index, sparse", 1024, 0, {{2048, true, false}, {2048, true, false}}, 2},
      {"out, window", 4096, 0, {{3072, true, false}}, 1},
      {"out, sparse", 2048, 0, {{3072, true, false}}, 1},
      {"n-gram projection", 1536, 0, {{15360, true, false}}, 1},
  };
  constexpr int kSlots = 12;
  char* a = put(nullptr, 64 * 8192 * 2);
  char* out = put(nullptr, 64 * 32768 * 2);
  cudaMemsetAsync(a, 0, 64 * 8192 * 2, g_cs);
  for (const Shape& s : shapes) {
    size_t bytes = 0;
    for (int i = 0; i < s.n; ++i) bytes += size_t(s.p[i].rows) * (s.k0 + s.k1) * (s.p[i].int8 ? 1 : 2) + (s.p[i].int8 ? size_t(s.p[i].rows) * ((s.k0 + s.k1) / 128) * 2 : 0) + 4096;
    char* mem = put(nullptr, bytes * kSlots);
    cudaMemsetAsync(mem, 0, bytes * kSlots, g_cs);
    std::printf("%-44s %5.1f MB\n", s.name, bytes / 1e6);
    for (int m : {1, 3, 5, 8, 16, 32}) {
      std::printf("   %2d rows:", m);
      for (int warps : {4, 8, 12}) {
        if (m > 8 && warps > 4) continue;
        const double t = timed([&](int slot) {
          char* p = mem + bytes * slot;
          auto take = [&](size_t n) { char* q = p; p += (n + 255) / 256 * 256; return q; };
          OnecatGemmMixedRowsDesc d{};
          d.a = a; d.a1 = s.k1 > 0 ? a : nullptr; d.k = s.k0 + s.k1; d.k0 = s.k1 > 0 ? s.k0 : 0; d.m = m; d.num_parts = s.n; d.warps = warps;
          size_t at = 0;
          for (int i = 0; i < s.n; ++i) {
            const size_t rows = s.p[i].rows;
            d.rows[i] = s.p[i].rows; d.gated |= int(s.p[i].gated) << i;
            d.weights[i] = take(rows * s.k0 * (s.p[i].int8 ? 1 : 2));
            if (s.p[i].int8) d.scales[i] = take(rows * (s.k0 / 128) * 2);
            if (s.k1 > 0) { d.weights1[i] = take(rows * s.k1); d.scales1[i] = take(rows * (s.k1 / 128) * 2); }
            d.outputs[i] = out + at; at += rows * m * 2;
          }
          return onecat_gemm_mixed_rows(&d, st) == ONECAT_OK;
        });
        std::printf("  %2d warps %5.1f", warps, t);
      }
      std::printf("\n");
      std::fflush(stdout);
    }
    cudaFree(mem);
    g_held.erase(std::find(g_held.begin(), g_held.end(), static_cast<void*>(mem)));
  }
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "no session: %s\n", onecat_last_error());
    return 1;
  }
  cudaSetDevice(0);
  const OnecatStream st = onecat_session_compute_stream(sess);
  g_cs = onecat::detail::unwrap_stream(st);
  std::mt19937 rng(20261229);
  const Case cases[] = {
      {"one matrix in INT8", 256, 0, {{64, true, false, false}}, 1},
      {"one in FP16", 192, 0, {{40, false, false, false}}, 1},
      {"rows that end inside a group", 64, 0, {{12, false, false, true}, {3, false, false, false}}, 2},
      {"router, latent and gated shared expert", 3072, 0, {{64, false, false, true}, {96, true, false, false}, {64, true, true, false}}, 3},
      {"five matrices of a sparse layer", 1024, 0, {{64, true, false, false}, {32, true, false, true}, {96, true, false, false}, {24, false, false, false}, {4, false, false, true}}, 5},
      {"two side by side", 1536, 384, {{96, true, false, false}}, 1},
      {"side by side in FP16, and a gate", 128, 64, {{40, false, false, false}}, 1},
      {"side by side, gated", 256, 1024, {{64, true, true, true}, {32, true, false, false}}, 2},
      {"more groups than half warps", 4096, 0, {{32, true, false, false}, {64, true, true, true}}, 2},
  };
  for (const Case& c : cases) run(c, st, rng);
  refuses(st);
  std::printf("%s: %d checks, %d failed\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
  std::fflush(stdout);
  if (argc > 1 && std::string(argv[1]) == "--bench") bench(st);
  for (void* p : g_held) cudaFree(p);
  onecat_session_destroy(sess);
  return g_failures == 0 ? 0 : 1;
}
