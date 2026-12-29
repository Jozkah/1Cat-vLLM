// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The step between two blocks with the output in parts on four ranks, against the all-reduce and the step
// one after the other: the sum has to be the same to the bit, and every rank has to end with the same bits.
// Plain all-reduces in between use the same channels. With --bench, times of both. Exit 77 with fewer than
// four GPUs that NVLink joins.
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
#include <vector>

namespace {

constexpr int H = 3072, W = 4, kMostRows = 9;
#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)

std::vector<float> noise(size_t n, float mean, float scale, unsigned seed) { std::mt19937 g(seed); std::normal_distribution<float> d(mean, scale); std::vector<float> v(n); for (auto& x : v) x = d(g); return v; }
std::vector<half> halves(const std::vector<float>& v) { std::vector<half> h(v.size()); for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]); return h; }

// What one of the two ways works on.
struct Way { half* part; float* streams; half* in; float* post; float* sums; };
struct Rank {
  OnecatSession sess = nullptr;
  OnecatStream st = nullptr;
  cudaStream_t cs = nullptr;
  OnecatComm comm = nullptr;
  half *out_norm = nullptr, *fn = nullptr, *in_norm = nullptr, *other = nullptr;
  float *base = nullptr, *scale = nullptr, *prev_post = nullptr;
  Way way[2];
};
Rank g_rank[W];

template <class T> T* room(size_t n) { T* p; OK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> void fill(Rank& r, T* p, const std::vector<T>& v) { OK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, r.cs)); OK(cudaStreamSynchronize(r.cs)); }
template <class T> std::vector<T> down(Rank& r, const T* p, size_t n) { std::vector<T> v(n); OK(cudaMemcpyAsync(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, r.cs)); OK(cudaStreamSynchronize(r.cs)); return v; }

OnecatHcPlainStepDesc step(const Rank& r, const Way& w, int rows) {
  OnecatHcPlainStepDesc d{};
  d.block_out_fp16 = w.part; d.out_norm_w_fp16 = r.out_norm; d.prev_post_fp32 = r.prev_post; d.streams_fp32 = w.streams; d.fn_weight_fp16 = r.fn; d.scale_fp32 = r.scale; d.base_fp32 = r.base;
  d.in_norm_w_fp16 = r.in_norm; d.out_fp16 = w.in; d.out_post_fp32 = w.post; d.sums_fp32 = w.sums; d.num_tokens = rows; d.hidden_size = H; d.norm_eps = 1e-5f; d.hc_eps = 1e-6f;
  return d;
}

void go(int which, int rows) {
  for (Rank& r : g_rank) {
    const Way& w = r.way[which];
    const auto d = step(r, w, rows);
    OK(cudaSetDevice(int(&r - g_rank)));
    if (which == 0) {
      ST(onecat_comm_all_reduce(r.comm, w.part, w.part, size_t(rows) * H, ONECAT_DTYPE_FP16, r.st));
      ST(onecat_hc_plain_step_fp16(&d, r.st));
    } else {
      ST(onecat_hc_plain_meet_step_fp16(r.comm, &d, r.st));
    }
  }
}

void sync() { for (Rank& r : g_rank) OK(cudaStreamSynchronize(r.cs)); }

int run(int rows, int round) {
  const auto streams = noise(size_t(rows) * 4 * H, 0.f, 1.5f, 100 + round);
  const auto post = noise(size_t(rows) * 4, 1.f, 0.4f, 200 + round);
  for (int i = 0; i < W; ++i) {
    Rank& r = g_rank[i];
    OK(cudaSetDevice(i));
    auto part = halves(noise(size_t(rows) * H, 0.05f, 0.4f, 1000 * round + i));
    if (round == 1) part[size_t(rows) * H / 2 + 5] = __float2half(std::nanf(""));  // What is no number stays none.
    if (round == 2) std::memset(&part[9], 0xff, 2);                               // The bits that stand for nothing yet.
    fill(r, r.prev_post, post);
    for (Way& w : r.way) { fill(r, w.part, part); fill(r, w.streams, streams); }
  }
  go(0, rows);
  // All-reduces of other sizes on the same channels.
  for (Rank& r : g_rank) { OK(cudaSetDevice(int(&r - g_rank))); ST(onecat_comm_all_reduce(r.comm, r.other, r.other, size_t(1 + round % 3) * H, ONECAT_DTYPE_FP16, r.st)); }
  go(1, rows);
  sync();
  int bad = 0;
  double off[3] = {};
  std::vector<half> sum0, in0;
  std::vector<float> x0;
  for (int i = 0; i < W; ++i) {
    Rank& r = g_rank[i];
    OK(cudaSetDevice(i));
    const auto a = down(r, r.way[0].part, size_t(rows) * H), b = down(r, r.way[1].part, size_t(rows) * H);
    if (std::memcmp(a.data(), b.data(), a.size() * 2) != 0) ++bad, std::printf("FAIL rows %d round %d rank %d: the sum has other bits\n", rows, round, i);
    const auto xa = down(r, r.way[0].streams, size_t(rows) * 4 * H), xb = down(r, r.way[1].streams, size_t(rows) * 4 * H);
    const auto ia = down(r, r.way[0].in, size_t(rows) * H), ib = down(r, r.way[1].in, size_t(rows) * H);
    const auto pa = down(r, r.way[0].post, size_t(rows) * 4), pb = down(r, r.way[1].post, size_t(rows) * 4);
    const auto apart = [&](double x, double y, double& most) { if (std::isnan(x) != std::isnan(y)) most = 1e9; else if (!std::isnan(x)) most = std::max(most, std::fabs(x - y)); };
    for (size_t k = 0; k < xa.size(); ++k) apart(xa[k], xb[k], off[0]);
    for (size_t k = 0; k < pa.size(); ++k) apart(pa[k], pb[k], off[1]);
    for (size_t k = 0; k < ia.size(); ++k) apart(__half2float(ia[k]), __half2float(ib[k]), off[2]);
    if (i == 0) { sum0 = b; in0 = ib; x0 = xb; }
    else if (std::memcmp(in0.data(), ib.data(), ib.size() * 2) != 0 || std::memcmp(x0.data(), xb.data(), xb.size() * 4) != 0) ++bad, std::printf("FAIL rows %d round %d: ranks 0 and %d end with other bits\n", rows, round, i);
  }
  if (off[0] > 2e-5 || off[1] > 1e-5 || off[2] > 5e-3) ++bad;
  if (bad || round == 0) std::printf("%s rows %d round %d: streams off by %.1e, weights %.1e, input %.1e\n", bad ? "FAIL" : "ok  ", rows, round, off[0], off[1], off[2]);
  std::fflush(stdout);
  return bad;
}

void bench(int rows) {
  double us[2];
  for (int which : {0, 1}) {
    constexpr int kTimes = 300;
    cudaEvent_t a[W], b[W];
    for (int i = 0; i < 10; ++i) go(which, rows);
    for (int i = 0; i < W; ++i) { OK(cudaSetDevice(i)); OK(cudaEventCreate(&a[i])); OK(cudaEventCreate(&b[i])); OK(cudaEventRecord(a[i], g_rank[i].cs)); }
    for (int i = 0; i < kTimes; ++i) go(which, rows);
    for (int i = 0; i < W; ++i) { OK(cudaSetDevice(i)); OK(cudaEventRecord(b[i], g_rank[i].cs)); }
    sync();
    float ms = 0;
    OK(cudaEventElapsedTime(&ms, a[0], b[0]));
    us[which] = ms * 1e3 / kTimes;
  }
  std::printf("rows %d: %.1f us one after the other, %.1f us together (one host thread starts all four ranks)\n", rows, us[0], us[1]);
}

}  // namespace

int main(int argc, char** argv) {
  // As in the engine: a rank that loads a kernel would wait for one that waits for it.
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  int gpus = 0;
  if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus < W) { std::puts("four GPUs needed"); return 77; }
  OnecatSession sessions[W];
  OnecatComm comms[W];
  for (int i = 0; i < W; ++i) { ST(onecat_session_create(i, &sessions[i])); }
  ST(onecat_comm_create_local_p2p(sessions, W, comms));
  if (!onecat_comm_has_nvlink_p2p(comms[0])) { std::puts("no NVLink between them"); return 77; }
  const auto on = halves(noise(H, 0.05f, 0.03f, 3)), fn = halves(noise(24 * 4 * H, 0.f, 0.02f, 4)), in = halves(noise(H, 0.5f, 0.2f, 5));
  const auto base = noise(24, 0.f, 1.f, 7), scale = noise(3, 1.f, 0.3f, 8);
  for (int i = 0; i < W; ++i) {
    Rank& r = g_rank[i];
    OK(cudaSetDevice(i));
    r.sess = sessions[i]; r.comm = comms[i]; r.st = onecat_session_comm_stream(r.sess); r.cs = onecat::detail::unwrap_stream(r.st);
    fill(r, r.out_norm = room<half>(H), on); fill(r, r.fn = room<half>(fn.size()), fn); fill(r, r.in_norm = room<half>(H), in);
    fill(r, r.base = room<float>(24), base); fill(r, r.scale = room<float>(3), scale); fill(r, r.other = room<half>(4 * H), halves(noise(4 * H, 0.f, 1e-3f, 11)));
    r.prev_post = room<float>(kMostRows * 4);
    for (Way& w : r.way) { w.part = room<half>(kMostRows * H); w.streams = room<float>(kMostRows * 4 * H); w.in = room<half>(kMostRows * H); w.post = room<float>(kMostRows * 4); w.sums = room<float>(kMostRows * 48 * 32); }
  }
  int bad = 0;
  for (int rows = 1; rows <= 8; ++rows) for (int round = 0; round < 6; ++round) bad += run(rows, round);
  const auto nine = step(g_rank[0], g_rank[0].way[1], 9);
  if (onecat_hc_plain_meet_step_fp16(comms[0], &nine, g_rank[0].st) != ONECAT_ERR_UNSUPPORTED) ++bad, std::puts("FAIL nine rows must be refused");
  if (onecat_hc_plain_meet_step_fp16(nullptr, &nine, g_rank[0].st) != ONECAT_ERR_INVALID_ARG) ++bad, std::puts("FAIL no ranks must be refused");
  if (argc > 1 && !std::strcmp(argv[1], "--bench")) for (int rows : {1, 2, 3, 4, 5, 6, 8}) bench(rows);
  std::puts(bad ? "FAILED" : "PASSED");
  return bad != 0;
}
