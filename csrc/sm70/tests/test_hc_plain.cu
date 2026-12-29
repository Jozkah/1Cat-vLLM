// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The step from one block to the next over unmixed streams against a reference on the host in FP64, with
// and without an output to add. With --bench, times beside the launches it replaces.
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

constexpr int H = 3072;
constexpr double EPS = 1e-5, HEPS = 1e-6;
OnecatStream st;
#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)
template <class T> T* up(const std::vector<T>& v) { T* p; OK(cudaMalloc(&p, v.size() * sizeof(T))); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); OK(cudaDeviceSynchronize()); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); OK(cudaDeviceSynchronize()); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
std::vector<float> noise(size_t n, float mean, float scale, unsigned seed) { std::mt19937 g(seed); std::normal_distribution<float> d(mean, scale); std::vector<float> v(n); for (auto& x : v) x = d(g); return v; }
std::vector<half> halves(const std::vector<float>& v) { std::vector<half> h(v.size()); for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]); return h; }
double sig(double x) { return 1 / (1 + std::exp(-x)); }

int run(int rows, bool add, bool bench) {
  auto x = noise(size_t(rows) * 4 * H, 0.f, 1.f, 1); const auto shared = noise(size_t(rows) * H, 0.f, 2.f, 9);
  for (int t = 0; t < rows; ++t) for (int s = 0; s < 4; ++s) for (int d = 0; d < H; ++d) x[(size_t(t) * 4 + s) * H + d] += shared[size_t(t) * H + d];  // Streams are alike.
  const auto o = halves(noise(size_t(rows) * H, 0.1f, 0.7f, 2)), ow = halves(noise(H, 0.05f, 0.03f, 3)), fn = halves(noise(24 * 4 * H, 0.f, 0.02f, 4)), iw = halves(noise(H, 0.5f, 0.2f, 5));
  const auto post = noise(size_t(rows) * 4, 1.f, 0.4f, 6), base = noise(24, 0.f, 1.f, 7), scale = noise(3, 1.f, 0.3f, 8);
  float* d_x = up(x); half* d_to = up(o); float* d_post = up(std::vector<float>(size_t(rows) * 4)); float* sums = up(std::vector<float>(size_t(rows) * 48 * 32));
  OnecatHcPlainStepDesc d{}; d.block_out_fp16 = add ? up(o) : nullptr; d.out_norm_w_fp16 = up(ow); d.prev_post_fp32 = up(post); d.streams_fp32 = d_x; d.fn_weight_fp16 = up(fn); d.scale_fp32 = up(scale); d.base_fp32 = up(base); d.in_norm_w_fp16 = up(iw);
  d.out_fp16 = d_to; d.out_post_fp32 = d_post; d.sums_fp32 = sums; d.num_tokens = rows; d.hidden_size = H; d.norm_eps = EPS; d.hc_eps = HEPS;
  ST(onecat_hc_plain_step_fp16(&d, st)); const auto gx = down(d_x, x.size()), gp = down(d_post, size_t(rows) * 4); const auto gt = down(d_to, size_t(rows) * H); double wx = 0, wp = 0, wt = 0;
  for (int t = 0; t < rows; ++t) {
    std::vector<double> X(4 * H); double oo = 0; for (int i = 0; i < H; ++i) oo += std::pow(__half2float(o[size_t(t) * H + i]), 2); const double io = 1 / std::sqrt(oo / H + EPS);
    double all = 0; for (int s = 0; s < 4; ++s) for (int i = 0; i < H; ++i) { double v = x[(size_t(t) * 4 + s) * H + i]; if (add) v += post[t * 4 + s] * io * __half2float(o[size_t(t) * H + i]) * __half2float(ow[i]); X[s * H + i] = v; all += v * v; wx = std::max(wx, std::fabs(v - gx[(size_t(t) * 4 + s) * H + i])); }
    const double ia = 1 / std::sqrt(all / (4 * H) + EPS); double pre[4]; for (int r = 0; r < 8; ++r) { double m = 0; for (int i = 0; i < 4 * H; ++i) m += X[i] * __half2float(fn[size_t(r) * 4 * H + i]); m *= ia; if (r < 4) pre[r] = sig(m * scale[0] + base[r]) + HEPS; else wp = std::max(wp, std::fabs(2 * sig(m * scale[1] + base[r]) + HEPS - gp[t * 4 + r - 4])); }
    std::vector<double> c(H); double cc = 0; for (int i = 0; i < H; ++i) { for (int s = 0; s < 4; ++s) c[i] += pre[s] * X[s * H + i]; cc += c[i] * c[i]; } const double ic = 1 / std::sqrt(cc / H + EPS);
    for (int i = 0; i < H; ++i) wt = std::max(wt, std::fabs(c[i] * ic * __half2float(iw[i]) - __half2float(gt[size_t(t) * H + i]))); }
  const bool good = wx < 2e-5 && wp < 1e-5 && wt < 2e-3; std::printf("%s rows %d%s: streams off by %.1e, weights %.1e, input %.1e\n", good ? "ok  " : "FAIL", rows, add ? "" : ", nothing to add", wx, wp, wt);
  if (bench) {
    float* pre = up(std::vector<float>(size_t(rows) * 4)); float* comb = up(std::vector<float>(size_t(rows) * 16)); float* ws = up(std::vector<float>(size_t(rows) * 160 + 200000)); std::vector<float> one(size_t(rows) * 16); for (size_t i = 0; i < one.size(); ++i) one[i] = i % 16 % 5 == 0; float* eye = up(one); half* normed = up(o);
    const cudaStream_t cs = onecat::detail::unwrap_stream(st);
    const auto old = [&] { OnecatRmsNormDesc n{}; n.input = d.block_out_fp16; n.weight = d.out_norm_w_fp16; n.output = normed; n.num_tokens = rows; n.hidden_size = H; n.eps = EPS; ST(onecat_rms_norm_fp16(&n, st));
      OnecatHcCollapseExpandDesc e{}; e.block_out = normed; e.hidden_inout_fp32 = d_x; e.post_fp32 = d.prev_post_fp32; e.comb_fp32 = eye; e.num_tokens = rows; e.hidden_size = H; ST(onecat_hc_expand_fp32(&e, st));
      OnecatHcMixesDesc m{}; m.hidden_fp32 = d_x; m.fn_weight_fp16 = d.fn_weight_fp16; m.scale_fp32 = d.scale_fp32; m.base_fp32 = d.base_fp32; m.out_pre_fp32 = pre; m.out_post_fp32 = d_post; m.out_comb_fp32 = comb; m.ws_mixes_fp32 = ws; m.num_tokens = rows; m.hidden_size = H; m.norm_eps = EPS; m.hc_eps = HEPS; m.sinkhorn_iters = 1; ST(onecat_hc_mixes_collapse_norm_fp16(&m, d.in_norm_w_fp16, d_to, st)); };
    double us[2]; for (int w = 0; w < 2; ++w) { const int n = rows > 256 ? 10 : 200; for (int i = 0; i < 5; ++i) { if (w) old(); else ST(onecat_hc_plain_step_fp16(&d, st)); } cudaEvent_t a, b; OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); OK(cudaEventRecord(a, cs)); for (int i = 0; i < n; ++i) { if (w) old(); else ST(onecat_hc_plain_step_fp16(&d, st)); } OK(cudaEventRecord(b, cs)); OK(cudaEventSynchronize(b)); float ms; OK(cudaEventElapsedTime(&ms, a, b)); us[w] = ms * 1e3 / n; }
    std::printf("rows %d: %.1f us in two launches, %.1f us as before\n", rows, us[0], us[1]); }
  return !good;
}

// Long passes: the output added and the next weights worked out in one launch, and in two.
int long_pass(int rows, bool bench) {
  const auto x = noise(size_t(rows) * 4 * H, 0.f, 1.f, 1); const auto o = halves(noise(size_t(rows) * H, 0.1f, 0.7f, 2)), fn = halves(noise(24 * 4 * H, 0.f, 0.02f, 4)), iw = halves(noise(H, 0.5f, 0.2f, 5));
  const auto post = noise(size_t(rows) * 4, 1.f, 0.4f, 6), base = noise(24, 0.f, 1.f, 7), scale = noise(3, 1.f, 0.3f, 8); std::vector<float> one(size_t(rows) * 16); for (size_t i = 0; i < one.size(); ++i) one[i] = i % 16 % 5 == 0;
  const half *d_o = up(o), *d_fn = up(fn), *d_iw = up(iw); const float *d_post = up(post), *d_base = up(base), *d_scale = up(scale), *eye = up(one); std::vector<std::vector<float>> streams, weights; std::vector<std::vector<half>> inputs; double us[2];
  for (int way : {0, 1}) {
    float *d_x = up(x), *pre = up(std::vector<float>(size_t(rows) * 4)), *next = up(std::vector<float>(size_t(rows) * 4)), *comb = up(std::vector<float>(size_t(rows) * 16)), *ws = up(std::vector<float>(size_t(rows) * 160 + 200000)); half* to = up(o);
    const auto go = [&] {
      if (way == 0) {
        OnecatHcCollapseExpandDesc e{}; e.block_out = d_o; e.hidden_inout_fp32 = d_x; e.post_fp32 = d_post; e.comb_fp32 = eye; e.num_tokens = rows; e.hidden_size = H; ST(onecat_hc_expand_fp32(&e, st));
        OnecatHcMixesDesc m{}; m.hidden_fp32 = d_x; m.fn_weight_fp16 = d_fn; m.scale_fp32 = d_scale; m.base_fp32 = d_base; m.out_pre_fp32 = pre; m.out_post_fp32 = next; m.out_comb_fp32 = comb; m.ws_mixes_fp32 = ws; m.num_tokens = rows; m.hidden_size = H; m.norm_eps = EPS; m.hc_eps = HEPS; m.sinkhorn_iters = 1; ST(onecat_hc_mixes_collapse_norm_fp16(&m, d_iw, to, st));
        return;
      }
      OnecatHcTransitionDesc t{}; t.prev_block_out = d_o; t.hidden_inout_fp32 = d_x; t.prev_post_fp32 = d_post; t.prev_comb_fp32 = eye; t.next_fn_weight_fp16 = d_fn; t.next_scale_fp32 = d_scale; t.next_base_fp32 = d_base; t.out_pre_fp32 = pre; t.out_post_fp32 = next; t.out_comb_fp32 = comb; t.ws_mixes_fp32 = ws; t.num_tokens = rows; t.hidden_size = H; t.norm_eps = EPS; t.hc_eps = HEPS; t.sinkhorn_iters = 1; ST(onecat_hc_expand_and_mixes_fp32(&t, st));
      OnecatHcCollapseExpandDesc c{}; c.hidden_fp32 = d_x; c.pre_fp32 = pre; c.norm_w_fp16 = d_iw; c.out_fp16 = to; c.num_tokens = rows; c.hidden_size = H; c.eps = EPS; ST(onecat_hc_collapse_norm_fp16(&c, st));
    };
    go(); streams.push_back(down(d_x, x.size())); weights.push_back(down(next, size_t(rows) * 4)); inputs.push_back(down(to, size_t(rows) * H));
    if (bench) { const cudaStream_t cs = onecat::detail::unwrap_stream(st); cudaEvent_t a, b; OK(cudaEventCreate(&a)); OK(cudaEventCreate(&b)); OK(cudaEventRecord(a, cs)); for (int i = 0; i < 20; ++i) go(); OK(cudaEventRecord(b, cs)); OK(cudaEventSynchronize(b)); float ms; OK(cudaEventElapsedTime(&ms, a, b)); us[way] = ms * 50; }
    for (void* p : {(void*)d_x, (void*)pre, (void*)next, (void*)comb, (void*)ws, (void*)to}) OK(cudaFree(p));
  }
  double wx = 0, wp = 0, wt = 0; for (size_t i = 0; i < streams[0].size(); ++i) wx = std::max(wx, double(std::fabs(streams[0][i] - streams[1][i]))); for (size_t i = 0; i < weights[0].size(); ++i) wp = std::max(wp, double(std::fabs(weights[0][i] - weights[1][i]))); for (size_t i = 0; i < inputs[0].size(); ++i) wt = std::max(wt, double(std::fabs(__half2float(inputs[0][i]) - __half2float(inputs[1][i]))));
  const bool good = wx < 2e-5 && wp < 2e-3 && wt < 4e-3; std::printf("%s long pass of %d rows, one launch against two: streams differ by %.1e, weights %.1e, input %.1e\n", good ? "ok  " : "FAIL", rows, wx, wp, wt); if (bench) std::printf("rows %d: %.0f us with the output added in a launch of its own, %.0f us together\n", rows, us[0], us[1]); return !good;
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess; ST(onecat_session_create(0, &sess)); ST(onecat_stream_create(sess, 0, &st)); OK(cudaSetDevice(0));
  const bool bench = argc > 1 && !std::strcmp(argv[1], "--bench"); int fails = 0;
  for (int rows : {1, 2, 3, 8, 31}) fails += run(rows, true, bench);
  fails += run(5, false, false);
  if (bench) for (int rows : {64, 1024, 4096}) fails += run(rows, true, true);
  for (int rows : {65, 508, 4096}) fails += long_pass(rows, bench);
  std::puts(fails ? "FAILED" : "PASSED"); return fails != 0;
}
