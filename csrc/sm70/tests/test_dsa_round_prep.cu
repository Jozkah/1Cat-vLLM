// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// onecat_attn_dsa_round_prep on four GPUs against the four calls it stands for (LayerNorm, KV write,
// index preparation, all-gather of the queries): the same bytes in every buffer, also the ones nobody
// may touch. The queries are read behind a one-launch top-k, as in the engine, with new ones in every
// step and a rank held back in turn. With --bench, the times of both ways.
#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
constexpr int R = 4, kPage = 64, kBlocks = 40, kHidden = 3072, kQ = 1024, kD = 256, kSteps = 6;
int fails = 0;
#define OK(x) do { if (cudaError_t e = (x); e != cudaSuccess) { std::fprintf(stderr, "cuda %s line %d\n", cudaGetErrorString(e), __LINE__); std::_Exit(2); } } while (0)
#define ST(x) do { if ((x) != ONECAT_OK) { std::fprintf(stderr, "%s line %d\n", onecat_last_error(), __LINE__); std::_Exit(2); } } while (0)
OnecatSession sess[R]; OnecatStream st[R]; OnecatComm comm[R];

struct Dev {
  std::vector<void*> all;
  template <class T> T* get(size_t n) { T* p; OK(cudaMalloc(&p, n * sizeof(T) + 64)); OK(cudaMemset(p, 0x5a, n * sizeof(T) + 64)); all.push_back(p); return p; }
  template <class T> T* put(const std::vector<T>& v) { T* p = get<T>(v.size()); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
  ~Dev() { OK(cudaDeviceSynchronize()); for (void* p : all) cudaFree(p); }
};
unsigned short half_of(float f) { return __half_as_ushort(__float2half(f)); }
std::vector<unsigned short> bell(size_t n, unsigned seed, float by) { std::mt19937 g(seed); std::normal_distribution<float> nd(0.f, 1.f); std::vector<unsigned short> v(n); for (auto& x : v) x = half_of(nd(g) * by); return v; }

// What the calls write, one set for either way.
struct Out {
  unsigned short* norm; unsigned char *k, *v; float *ks, *vs; signed char* ik; float *iks, *iw; unsigned short* q[kSteps];
};

void run(int rows, OnecatKvCodec codec, bool holes, int bench) {
  std::mt19937 rng(rows + 100 * codec); const int seqs = 1 + rows / 8, ctx = kBlocks * kPage, own = kBlocks / R;
  std::vector<int> t2s(rows), pos(rows), bt(size_t(seqs) * kBlocks);
  for (int i = 0; i < rows; ++i) { t2s[i] = holes && rng() % 7 == 0 ? -1 : i % seqs; pos[i] = holes && rng() % 9 == 0 ? -1 : (i * 61 + 5) % ctx; }
  for (int a = 0; a < seqs; ++a) for (int b = 0; b < kBlocks; ++b) bt[size_t(a) * kBlocks + b] = a * kBlocks + b;  // Cells of their own, so that no two rows write one.
  std::atomic<int> ready{0}, wrong{0}, not_taken{0}; double us[2] = {};
  auto rank = [&](int r) {
    OK(cudaSetDevice(r)); cudaStream_t cs = onecat::detail::unwrap_stream(st[r]); Dev d;
    const size_t cells = size_t(seqs) * own * kPage, cell = codec == ONECAT_KV_FP16 ? 2 * kD : kD;
    int *d_t2s = d.put(t2s), *d_pos = d.put(pos), *d_bt = d.put(bt);
    std::vector<unsigned short*> x, kv, ikw, q;  // New inputs in every step; the ranks' queries differ.
    for (int i = 0; i < kSteps; ++i) { x.push_back(d.put(bell(size_t(rows) * kHidden, 1000 + i, 1.f))); kv.push_back(d.put(bell(size_t(rows) * 2 * kD, 2000 + i, 3.f))); ikw.push_back(d.put(bell(size_t(rows) * 132, 3000 + i, 1.f))); q.push_back(d.put(bell(size_t(rows) * kQ, 4000 + 10 * i + r, 1.f))); }
    auto *w = d.put(bell(kHidden, 1, 1.f)), *b = d.put(bell(kHidden, 2, .1f)), *iw = d.put(bell(128, 3, 1.f)), *ib = d.put(bell(128, 4, .1f));
    Out o[2]; for (auto& s : o) { s.norm = d.get<unsigned short>(size_t(rows) * kHidden); s.k = d.get<unsigned char>(cells * cell); s.v = d.get<unsigned char>(cells * cell); s.ks = d.get<float>(cells); s.vs = d.get<float>(cells); s.ik = d.get<signed char>(cells * 128); s.iks = d.get<float>(cells * 2); s.iw = d.get<float>(size_t(rows) * 4); for (auto& a : s.q) a = d.get<unsigned short>(size_t(R) * rows * kQ); }
    // The launch behind which the queries are complete.
    const int stride = own * kPage; std::vector<int> lb(size_t(seqs) * own), cnt(seqs, own), zero(rows, 0), at(rows, ctx - 1); for (int a = 0; a < seqs; ++a) for (int c = 0; c < own; ++c) lb[size_t(a) * own + c] = c * R + r;
    OnecatMlaTopkLocalDesc t{}; t.scores_fp16 = d.put(bell(size_t(rows) * stride, 5 + r, 1.f)); t.token_to_seq = d.put(zero); t.positions = d.put(at); t.owned_lb = d.put(lb); t.owned_counts = d.put(cnt); t.out_topk_i32 = d.get<int>(size_t(rows) * 2048); t.num_rows = rows; t.score_stride = stride; t.max_owned_blocks = own; t.page_size_comp = kPage; t.ratio = 1; t.elem_group_size = 1; t.topk = 2048;
    auto everyone = [&] { ST(onecat_attn_mla_index_topk_direct(comm[r], &t, st[r])); };
    auto step = [&](int i, bool one, Out& s) {
      OnecatLayerNormDesc n{}; n.input = x[i]; n.weight = w; n.bias = b; n.output = s.norm; n.num_tokens = rows; n.hidden_size = kHidden; n.eps = 1e-6f;
      OnecatDcpMqaKvWriteDesc k{}; k.k_src_fp16 = kv[i]; k.v_src_fp16 = kv[i] + kD; k.k_cache = s.k; k.v_cache = s.v; if (codec != ONECAT_KV_FP16) { k.k_scales = s.ks; k.v_scales = s.vs; } k.block_table = d_bt; k.token_to_seq = d_t2s; k.positions = d_pos; k.num_tokens = rows; k.k_row_stride = k.v_row_stride = 2 * kD; k.num_kv_heads = 1; k.head_dim = kD; k.max_blocks_per_seq = kBlocks; k.block_size = kPage; k.dcp_size = R; k.dcp_rank = r; k.kv_codec = codec;
      OnecatDsaIndexerPrepDesc p{}; p.k_raw_fp16 = ikw[i]; p.k_norm_weight_fp16 = iw; p.k_norm_bias_fp16 = ib; p.weights_raw_fp16 = ikw[i] + size_t(rows) * 128; p.k_cache_i8 = s.ik; p.k_scales_fp32 = s.iks; p.q_weights_out_fp32 = s.iw; p.block_table = d_bt; p.token_to_seq = d_t2s; p.positions = d_pos; p.num_tokens = rows; p.idx_heads = 4; p.max_blocks_per_seq = kBlocks; p.block_size = kPage; p.dcp_size = R; p.dcp_rank = r; p.norm_eps = 1e-6f; p.weights_scale = 0.0441942f;
      const void* all = nullptr;
      if (one) { ST(onecat_attn_dsa_round_prep(comm[r], &n, &k, &p, q[i], kQ, &all, st[r])); if ((all != nullptr) != (rows <= 64)) not_taken++; }
      if (all == nullptr) { ST(onecat_layernorm_fp16(&n, st[r])); ST(onecat_dcp_mqa_kv_write(&k, st[r])); ST(onecat_dsa_indexer_prep_int8(&p, st[r])); ST(onecat_comm_all_gather(comm[r], q[i], s.q[i], size_t(rows) * kQ, ONECAT_DTYPE_FP16, st[r])); }
      return all; };
    for (int i = 0; i < kSteps; ++i) step(i, false, o[0]);
    for (int i = 0; i < kSteps; ++i) {
      if (i % R == r) OK(cudaLaunchHostFunc(cs, [](void*) { const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(400); while (std::chrono::steady_clock::now() < until) {} }, nullptr));
      const void* all = step(i, true, o[1]);
      if (all != nullptr) { everyone(); OK(cudaMemcpyAsync(o[1].q[i], all, size_t(R) * rows * kQ * 2, cudaMemcpyDeviceToDevice, cs)); everyone(); }
    }
    OK(cudaStreamSynchronize(cs));
    auto same = [&](const char* what, const void* a, const void* c, size_t bytes) {
      std::vector<unsigned char> u(bytes), v(bytes); OK(cudaMemcpy(u.data(), a, bytes, cudaMemcpyDeviceToHost)); OK(cudaMemcpy(v.data(), c, bytes, cudaMemcpyDeviceToHost)); size_t off = 0, first = 0; for (size_t j = 0; j < bytes; ++j) if (u[j] != v[j] && off++ == 0) first = j;
      if (off) { wrong++; std::printf("  rank %d, %s: %zu of %zu bytes differ, first at %zu\n", r, what, off, bytes, first); } };
    same("norm", o[0].norm, o[1].norm, size_t(rows) * kHidden * 2); same("keys", o[0].k, o[1].k, cells * cell + 64); same("values", o[0].v, o[1].v, cells * cell + 64); same("key scales", o[0].ks, o[1].ks, cells * 4); same("value scales", o[0].vs, o[1].vs, cells * 4);
    same("index keys", o[0].ik, o[1].ik, cells * 128 + 64); same("index scales", o[0].iks, o[1].iks, cells * 8); same("index weights", o[0].iw, o[1].iw, size_t(rows) * 16); for (int i = 0; i < kSteps; ++i) { char name[32]; std::snprintf(name, sizeof name, "queries of step %d", i); same(name, o[0].q[i], o[1].q[i], size_t(R) * rows * kQ * 2); }
    auto line_up = [&] { OK(cudaStreamSynchronize(cs)); const int n = ready.fetch_add(1) + 1, goal = (n + R - 1) / R * R; while (ready.load() < goal) {} };
    for (int z = 0; bench > 0 && z < 2; ++z) {
      cudaEvent_t a, c; OK(cudaEventCreate(&a)); OK(cudaEventCreate(&c)); line_up(); for (int i = 0; i < 20; ++i) step(0, z, o[z]);
      OK(cudaEventRecord(a, cs)); for (int i = 0; i < bench; ++i) step(0, z, o[z]); OK(cudaEventRecord(c, cs)); OK(cudaEventSynchronize(c)); float ms; OK(cudaEventElapsedTime(&ms, a, c)); if (r == 0) us[z] = ms * 1e3 / bench; cudaEventDestroy(a); cudaEventDestroy(c);
    }
    line_up();
  };
  std::vector<std::thread> th; for (int r = 0; r < R; ++r) th.emplace_back(rank, r); for (auto& x : th) x.join();
  const bool bad = wrong || not_taken; fails += bad;
  std::printf("%s %3d rows, codec %d%s", bad ? "FAIL" : "ok  ", rows, int(codec), holes ? ", rows of nobody" : ""); if (not_taken) std::printf(": %d calls were taken or left the wrong way", not_taken.load());
  if (bench) std::printf(" | %.1f > %.1f us", us[0], us[1]);
  std::puts(""); std::fflush(stdout);
}

// Refused before anything is launched.
void refusals() {
  OnecatLayerNormDesc n{}; OnecatDcpMqaKvWriteDesc k{}; OnecatDsaIndexerPrepDesc p{}; unsigned short q[8]; const void* all = q; int bad = 0;
  for (int r = 0; r < R; ++r) {
    bad += onecat_attn_dsa_round_prep(nullptr, &n, &k, &p, q, kQ, &all, st[r]) != ONECAT_ERR_INVALID_ARG; bad += onecat_attn_dsa_round_prep(comm[r], nullptr, &k, &p, q, kQ, &all, st[r]) != ONECAT_ERR_INVALID_ARG;
    bad += onecat_attn_dsa_round_prep(comm[r], &n, nullptr, &p, q, kQ, &all, st[r]) != ONECAT_ERR_INVALID_ARG; bad += onecat_attn_dsa_round_prep(comm[r], &n, &k, nullptr, q, kQ, &all, st[r]) != ONECAT_ERR_INVALID_ARG;
    bad += onecat_attn_dsa_round_prep(comm[r], &n, &k, &p, nullptr, kQ, &all, st[r]) != ONECAT_ERR_INVALID_ARG; bad += onecat_attn_dsa_round_prep(comm[r], &n, &k, &p, q, kQ, nullptr, st[r]) != ONECAT_ERR_INVALID_ARG;
  }
  fails += bad != 0; std::printf("%s refusals\n", bad ? "FAIL" : "ok  ");
}
}  // namespace

int main(int argc, char** argv) {
  const int bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0 ? 300 : 0;
  int n = 0; if (cudaGetDeviceCount(&n) != cudaSuccess || n < R) { std::puts("SKIPPED: needs four GPUs"); return 0; }
  for (int r = 0; r < R; ++r) { ST(onecat_session_create(r, &sess[r])); st[r] = onecat_session_compute_stream(sess[r]); }
  ST(onecat_comm_create_local_p2p(sess, R, comm)); if (!onecat_comm_has_nvlink_p2p(comm[0])) { std::puts("SKIPPED: no NVLink"); return 0; }
  if (!bench) { refusals(); for (OnecatKvCodec c : {ONECAT_KV_FP16, ONECAT_KV_FP8_E4M3, ONECAT_KV_INT8_PER_TOKEN_HEAD}) for (bool holes : {false, true}) for (int rows : {1, 2, 3, 4, 8, 13, 24, 64}) run(rows, c, holes, 0); run(65, ONECAT_KV_FP8_E4M3, false, 0); }
  else for (int rows : {1, 2, 4, 8, 16, 32, 64}) run(rows, ONECAT_KV_FP8_E4M3, false, bench);
  std::printf("%s\n", fails ? "FAILED" : "PASSED"); return fails != 0;
}
