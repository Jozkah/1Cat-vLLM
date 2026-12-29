// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Latent attention over a short token list with a learned sink, step by step against a reference on the
// host: cached rows, per-head products, partial sums of the four ranks of a DCP group (one GPU stands in
// for them), their combination. And the FP16 products of the shapes that such a layer has.
#include "onecat/ops.h"
#include "onecat/runtime.h"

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

constexpr int R = 4, B = 16, POS = 4096;
OnecatSession sess;
OnecatStream st;
int fails = 0;
#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::exit(2); } } while (0)
template <class T> T* up(const std::vector<T>& v) { T* p; OK(cudaMalloc(&p, v.size() * sizeof(T) + 256)); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); OK(cudaDeviceSynchronize()); return p; }
template <class T> T* room(size_t n) { T* p; OK(cudaMalloc(&p, n * sizeof(T) + 256)); OK(cudaMemset(p, 0, n * sizeof(T) + 256)); OK(cudaDeviceSynchronize()); return p; }
template <class T> std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); OK(cudaDeviceSynchronize()); OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
std::vector<half> noise(size_t n, float scale, unsigned seed) { std::mt19937 g(seed); std::normal_distribution<float> d(0.f, scale); std::vector<half> v(n); for (auto& x : v) x = __float2half(d(g)); return v; }
void check(bool good, const char* what, int a, int b, int c, double worst) { std::printf("%s %s %d %d %d: off by %.2e rms\n", good ? "ok  " : "FAIL", what, a, b, c, worst); std::fflush(stdout); fails += !good; }

void product(int m, int n, int k) {
  const auto a = noise(size_t(m) * k, 1.f, 1), b = noise(size_t(n) * k, 0.05f, 2); half* c = room<half>(size_t(m) * n);
  OnecatGemmFp16Desc d{}; d.a = up(a); d.b = up(b); d.c = c; d.m = m; d.n = n; d.k = k; d.alpha = 1.f; ST(onecat_gemm_fp16(sess, &d, st)); const auto got = down(c, size_t(m) * n);
  double e = 0, s = 0; for (int i = 0; i < m; ++i) for (int j = 0; j < n; j += 7) { double v = 0; for (int x = 0; x < k; ++x) v += double(__half2float(a[size_t(i) * k + x])) * __half2float(b[size_t(j) * k + x]); const double u = __half2float(got[size_t(i) * n + j]); e += (u - v) * (u - v); s += v * v; }
  check(std::sqrt(e / s) < 5e-3, "product rows, outputs, inputs", m, n, k, std::sqrt(e / s)); cudaFree(c); cudaFree(const_cast<void*>(d.a)); cudaFree(const_cast<void*>(d.b));
}

void by_head(int m, int H, int from_step, int k, int n, int to_step) {
  const auto a = noise(size_t(m) * H * from_step, 1.f, 3), b = noise(size_t(H) * n * k, 0.05f, 4); half* c = room<half>(size_t(m) * H * to_step);
  OnecatGemmFp16StridedBatchedDesc d{}; d.a = up(a); d.b = up(b); d.c = c; d.stride_a = from_step; d.stride_b = int64_t(n) * k; d.stride_c = to_step; d.m = m; d.n = n; d.k = k; d.lda = H * from_step; d.ldb = k; d.ldc = H * to_step; d.batch_count = H; d.alpha = 1.f;
  ST(onecat_gemm_fp16_strided_batched(sess, &d, st)); const auto got = down(c, size_t(m) * H * to_step); double e = 0, s = 0;
  for (int i = 0; i < m; ++i) for (int h = 0; h < H; ++h) for (int j = 0; j < n; j += 3) { double v = 0; for (int x = 0; x < k; ++x) v += double(__half2float(a[(size_t(i) * H + h) * from_step + x])) * __half2float(b[(size_t(h) * n + j) * k + x]); const double u = __half2float(got[(size_t(i) * H + h) * to_step + j]); e += (u - v) * (u - v); s += v * v; }
  check(std::sqrt(e / s) < 2e-3, "product by head, rows, heads, outputs", m, H, n, std::sqrt(e / s));
}

// Queries whose rotated part comes in halves and is turned where it is, against the same in pairs.
void in_halves(int rows, int H) {
  const auto q = noise(size_t(rows) * H * 256, 1.f, 21), raw = noise(size_t(rows) * 576, 1.f, 22), norm = noise(512, 1.f, 23);
  std::vector<half> whole(size_t(rows) * H * 576); std::vector<float> cs(size_t(POS) * 64); std::vector<int> pos(rows);
  for (int p = 0; p < POS; ++p) for (int i = 0; i < 32; ++i) { const double a = p * std::pow(1e4, -i / 32.0); cs[size_t(p) * 64 + i] = float(std::cos(a)); cs[size_t(p) * 64 + 32 + i] = float(std::sin(a)); }
  for (int i = 0; i < rows; ++i) pos[i] = 17 * i + 3;
  for (size_t h = 0; h < size_t(rows) * H; ++h) for (int i = 0; i < 32; ++i) { whole[h * 576 + 512 + i] = q[h * 256 + 192 + 2 * i]; whole[h * 576 + 544 + i] = q[h * 256 + 193 + 2 * i]; }
  half *pairs = up(q), *out = up(std::vector<half>(whole.size())), *here = up(whole);
  std::vector<float> back(cs.size()); std::vector<int> turn(rows);  // The table from its end, for the second way.
  for (int p = 0; p < POS; ++p) std::copy_n(&cs[size_t(p) * 64], 64, &back[size_t(POS - 1 - p) * 64]);
  for (int i = 0; i < rows; ++i) turn[i] = POS - 1 - std::min(pos[i], POS - 1);
  OnecatMlaLatent576PrepDesc p{}; p.kv_a_raw_fp16 = up(raw); p.kv_norm_w_fp16 = up(norm); p.cos_sin_cache = up(cs); p.positions = up(pos); p.max_position = POS; p.num_tokens = rows; p.num_q_heads = H; p.q_out_stride = 576; p.q_out_offset = 512; p.dcp_size = 1; p.norm_eps = 1e-5f;
  p.q_rope_in_fp16 = pairs; p.q_rope_out_fp16 = out; p.q_in_stride = 256; p.q_in_offset = 192; ST(onecat_attn_mla_latent576_prep_fp16(&p, st));
  p.q_rope_in_fp16 = p.q_rope_out_fp16 = here; p.q_in_stride = 576; p.q_in_offset = 512; p.q_in_halves = 1; p.cos_sin_cache = up(back); p.rope_rows = up(turn); ST(onecat_attn_mla_latent576_prep_fp16(&p, st));
  const auto a = down(out, whole.size()), b = down(here, whole.size()); int wrong = 0;
  for (size_t h = 0; h < size_t(rows) * H; ++h) wrong += std::memcmp(&a[h * 576 + 512], &b[h * 576 + 512], 128) != 0;
  check(wrong == 0, "queries turned in place, rows, heads", rows, H, 0, wrong);
}

// `rows` tokens after `before` cached ones; lists of the last `window`, `topk` places long.
void attention(int H, int before, int rows, int topk, bool ropes = true, bool sinks = true, bool nope = true, int window = 512) {
  const int ctx = before + rows, LB = 300; std::vector<int> table(LB, -1); for (int i = 0; i * B < ctx; ++i) table[i] = (i * 7 + 5) % 256;
  std::vector<float> cs(size_t(POS) * 64); for (int p = 0; p < POS; ++p) for (int i = 0; i < 32; ++i) { const double a = p * std::pow(1e4, -i / 32.0); cs[size_t(p) * 64 + i] = float(std::cos(a)); cs[size_t(p) * 64 + 32 + i] = float(std::sin(a)); }
  const auto raw = noise(size_t(ctx) * 576, 1.5f, 5), q0 = noise(size_t(R) * rows * H * 576, 0.6f, 6); auto q = q0; for (size_t i = 0; i < q.size(); ++i) if ((i % 576 >= 512 && !ropes) || (i % 576 < 512 && !nope)) q[i] = __float2half(0.f); std::vector<half> norm(512); { const auto n = noise(512, 0.2f, 7); for (int i = 0; i < 512; ++i) norm[i] = __float2half(1.f + __half2float(n[i])); }
  std::vector<float> sink(size_t(R) * H); for (int i = 0; i < R * H; ++i) sink[i] = sinks ? 0.3f * (i % 11) - 1.f : -1e30f;
  std::vector<int> t2s(ctx, 0), pos(ctx), qsl = {0, rows}, last(rows); for (int i = 0; i < ctx; ++i) pos[i] = i; for (int i = 0; i < rows; ++i) last[i] = before + i;
  // The rotation of the queries is the prep kernel's; here they are rotated already.
  int *d_t2s = up(t2s), *d_bt = up(table), *d_qsl = up(qsl), *d_last = up(last), *list = room<int>(size_t(rows) * topk); half *d_q = up(q), *d_raw = up(raw), *d_norm = up(norm); float* d_cs = up(cs); int* d_all = up(pos);
  ST(onecat_attn_recent_positions(d_last, list, rows, window, topk, st));
  const size_t sums = (size_t(rows) * H * 512 * 2 + 255) & ~size_t(255), part = sums + ((size_t(rows) * H * 4 + 255) & ~size_t(255)); std::vector<unsigned char*> out(R); std::vector<int8_t*> lats(R); std::vector<float*> scs(R); std::vector<half*> krs(R); void* work = room<char>(64 << 20);
  for (int r = 0; r < R; ++r) {
    int8_t* lat = room<int8_t>(size_t(65) * B * 512); float* sc = room<float>(size_t(65) * B * 8); half* rope = room<half>(size_t(65) * B * 64); lats[r] = lat; scs[r] = sc; krs[r] = rope;
    OnecatMlaLatent576PrepDesc p{}; p.kv_a_raw_fp16 = d_raw; p.kv_norm_w_fp16 = d_norm; p.c_kv_cache_i8 = lat; p.c_kv_scales_fp32 = sc; p.k_rope_cache_fp16 = rope; p.cos_sin_cache = d_cs; p.block_table = d_bt; p.token_to_seq = d_t2s; p.positions = d_all; p.num_tokens = ctx; p.max_position = POS; p.max_blocks_per_seq = LB; p.block_size = B; p.dcp_size = R; p.dcp_rank = r; p.virtual_dummy_block = 256; p.phys_dummy_block = 64; p.write_paged = 1; p.norm_eps = 1e-5f;
    ST(onecat_attn_mla_latent576_prep_fp16(&p, st));
    out[r] = room<unsigned char>(part * R); OnecatMlaDcpLatent576AttnDesc a{}; a.q_fp16 = d_q; a.c_kv_cache_i8 = lat; a.c_kv_scales_fp32 = sc; a.k_rope_cache_fp16 = rope; a.block_table = d_bt; a.token_to_seq = d_t2s; a.query_start_loc = d_qsl; a.positions = d_last; a.topk_indices = list; a.out_local_fp16 = out[r]; a.lse_local_fp32 = reinterpret_cast<float*>(out[r] + sums);
    a.workspace = work; a.workspace_bytes = 64 << 20; a.peer_stride_bytes = int64_t(part); a.num_tokens = rows; a.local_q_heads = H; a.max_blocks_per_seq = LB; a.block_size = B; a.topk = topk; a.dcp_size = R; a.dcp_rank = r; a.virtual_dummy_block = 256; a.phys_dummy_block = 64; a.softmax_scale = 1.f / 16;
    ST(onecat_attn_mla_dcp_latent576(sess, &a, st)); OK(cudaDeviceSynchronize());
  }
  std::vector<std::vector<int8_t>> cached(R); std::vector<std::vector<float>> scales(R); std::vector<std::vector<half>> ropes_of(R); for (int r = 0; r < R; ++r) { cached[r] = down(lats[r], size_t(65) * B * 512); scales[r] = down(scs[r], size_t(65) * B * 8); ropes_of[r] = down(krs[r], size_t(65) * B * 64); }
  std::vector<double> lat(size_t(ctx) * 512), kr(size_t(ctx) * 64); for (int t = 0; t < ctx; ++t) { double s = 0; for (int i = 0; i < 512; ++i) s += std::pow(__half2float(raw[size_t(t) * 576 + i]), 2); const double inv = 1 / std::sqrt(s / 512 + 1e-5); for (int i = 0; i < 512; ++i) lat[size_t(t) * 512 + i] = __half2float(raw[size_t(t) * 576 + i]) * inv * __half2float(norm[i]);
    for (int i = 0; i < 32; ++i) { const double x = __half2float(raw[size_t(t) * 576 + 512 + 2 * i]), y = __half2float(raw[size_t(t) * 576 + 513 + 2 * i]), c = cs[size_t(t) * 64 + i], z = cs[size_t(t) * 64 + 32 + i]; kr[size_t(t) * 64 + i] = x * c - y * z; kr[size_t(t) * 64 + 32 + i] = y * c + x * z; } }  // First halves of the pairs, then the second ones, as in the queries.
  { double el = 0, sl = 0, er = 0, sr = 0; int wrong = 0, first = -1; for (int t = 0; t < ctx; ++t) { const double was = el; const int vb = table[t / B], r = vb % R; const size_t row = size_t(vb / R) * B + t % B; for (int d = 0; d < 512; ++d) { const double u = double(cached[r][row * 512 + d]) * scales[r][row * 8 + d / 64], v = lat[size_t(t) * 512 + d]; el += (u - v) * (u - v); sl += v * v; } for (int d = 0; d < 64; ++d) { const double u = __half2float(ropes_of[r][row * 64 + d]), v = kr[size_t(t) * 64 + d]; er += (u - v) * (u - v); sr += v * v; } if (el - was > 5) { ++wrong; if (first < 0) first = t; } }
    if (wrong) std::printf("%d cached rows wrong, the first is token %d in block %d\n", wrong, first, table[first / B]);
    check(std::sqrt(el / sl) < 0.02, "cached latents", H, before, rows, std::sqrt(el / sl)); check(std::sqrt(er / sr) < 2e-3, "cached rope parts", H, before, rows, std::sqrt(er / sr)); }
  for (int g = 0; g < R; ++g) {  // What rank g puts together from the four.
    unsigned char* got = room<unsigned char>(part * R); for (int r = 0; r < R; ++r) OK(cudaMemcpy(got + r * part, out[r] + g * part, part, cudaMemcpyDeviceToDevice)); half* to = room<half>(size_t(rows) * H * 512); std::vector<float> mine(sink.begin() + g * H, sink.begin() + (g + 1) * H);
    OnecatMlaDcpCombineDesc c{}; c.out_partials_fp16 = got; c.lse_partials_fp32 = reinterpret_cast<float*>(got + sums); c.attn_sink_fp32 = up(mine); c.out_fp16 = to; c.peer_stride_bytes = int64_t(part); c.num_tokens = rows; c.num_q_heads = H; c.head_dim = 512; c.num_shards = R; c.max_position = POS; ST(onecat_attn_mla_dcp_combine_invrope(&c, st)); const auto have = down(to, size_t(rows) * H * 512);
    double e = 0, s = 0; for (int i = 0; i < rows; ++i) for (int h = 0; h < H; ++h) { const half* qq = &q[((size_t(g) * rows + i) * H + h) * 576]; const int p = before + i, from = std::max(0, p - window + 1); std::vector<double> l; double top = mine[h]; for (int t = from; t <= p; ++t) { double v = 0; for (int d = 0; d < 512; ++d) v += double(__half2float(qq[d])) * lat[size_t(t) * 512 + d]; for (int d = 0; d < 64; ++d) v += double(__half2float(qq[512 + d])) * kr[size_t(t) * 64 + d]; l.push_back(v / 16); top = std::max(top, v / 16); }
      double z = std::exp(mine[h] - top); std::vector<double> o(512); for (int t = from; t <= p; ++t) { const double w = std::exp(l[t - from] - top); z += w; for (int d = 0; d < 512; ++d) o[d] += w * lat[size_t(t) * 512 + d]; } for (int d = 0; d < 512; ++d) { const double u = __half2float(have[(size_t(i) * H + h) * 512 + d]), v = o[d] / z; e += (u - v) * (u - v); s += v * v; } }
    if (g == 0 || std::sqrt(e / s) > 0.02) check(std::sqrt(e / s) < 0.02, "attention heads, cached, rows", H, before, rows, std::sqrt(e / s)); cudaFree(got); cudaFree(to);
  }
}

}  // namespace

int main() {
  ST(onecat_session_create(0, &sess)); ST(onecat_stream_create(sess, 0, &st)); OK(cudaSetDevice(0));
  for (int m : {1, 5, 9, 40}) { product(m, 1024, 3072); product(m, 576, 3072); product(m, 2048, 1024); product(m, 4096, 1024); product(m, 2048, 3072); product(m, 4096, 3072); product(m, 3072, 2048); product(m, 3072, 4096); product(m, 3072, 1536); product(m, 16, 3072); }
  for (int m : {1, 5, 40}) for (int H : {8, 16}) { by_head(m, H, 256, 192, 512, 576); by_head(m, H, 512, 512, 256, 256); }
  for (int m : {1, 5, 40}) for (int H : {8, 16}) in_halves(m, H);
  std::puts("-- without rope"); attention(8, 0, 5, 512, false); std::puts("-- without sink"); attention(8, 0, 5, 512, true, false); std::puts("-- rope only"); attention(8, 0, 5, 512, true, true, false); std::puts("-- one token"); attention(8, 0, 1, 512); std::puts("-- all");
  for (int H : {8, 16}) { attention(H, 0, 5, 512); attention(H, 0, 5, 2048); attention(H, 700, 1, 512); attention(H, 700, 3, 2048); attention(H, 60, 40, 512); attention(H, 900, 100, 512); }
  std::puts("-- long passes over long lists"); attention(8, 0, 33, 2048, true, true, true, 2048); attention(8, 700, 64, 2048, true, true, true, 2048); attention(8, 3500, 50, 2048, true, true, true, 2048);
  std::puts(fails ? "FAILED" : "PASSED"); return fails != 0;
}
