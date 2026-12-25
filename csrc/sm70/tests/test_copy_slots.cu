// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_copy_slots_async: every byte of the arrays is what copying each slot
// by itself leaves, in the slots that are written and in all others. Arrays of
// many sizes, one of them not in whole 16-byte words and one that starts beside
// a word; more arrays and more slots than one launch takes; one slot copied to
// several; launched directly and replayed from a graph.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "onecat/runtime.h"
#include "runtime/internal.hpp"

namespace {

#define REQUIRE(cond, ...)                                      \
  do {                                                          \
    if (!(cond)) {                                              \
      std::printf("[FAIL] line %d: ", __LINE__);                \
      std::printf(__VA_ARGS__);                                 \
      std::printf(" (last_error='%s')\n", onecat_last_error()); \
      return false;                                             \
    }                                                           \
  } while (0)

struct Array {
  size_t bytes;  // of a slot
  size_t skip;   // where it begins in its allocation
  char* dev = nullptr;
  std::vector<char> host;
};

bool run(OnecatStream stream, const std::vector<size_t>& sizes, int slots,
         const std::vector<int32_t>& src, const std::vector<int32_t>& dst,
         bool recorded) {
  std::mt19937_64 rng(sizes.size() * 1000 + slots);
  std::vector<Array> arrays;
  std::vector<void*> ptrs;
  for (size_t i = 0; i < sizes.size(); ++i) {
    Array a{sizes[i], i == 3 ? size_t{8} : size_t{0}};
    a.host.resize(a.skip + a.bytes * slots + 64);
    for (size_t b = 0; b + 8 <= a.host.size(); b += 8) {
      const uint64_t v = rng();
      std::memcpy(&a.host[b], &v, 8);
    }
    REQUIRE(cudaMalloc(&a.dev, a.host.size()) == cudaSuccess, "no memory");
    REQUIRE(cudaMemcpy(a.dev, a.host.data(), a.host.size(),
                       cudaMemcpyHostToDevice) == cudaSuccess,
            "upload");
    ptrs.push_back(a.dev + a.skip);
    arrays.push_back(std::move(a));
  }
  const auto call = [&] {
    return onecat_copy_slots_async(
        ptrs.data(), sizes.data(), static_cast<int32_t>(sizes.size()),
        src.data(), dst.data(), static_cast<int32_t>(src.size()), stream);
  };
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  if (recorded) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    REQUIRE(
        cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal) == cudaSuccess,
        "capture");
    REQUIRE(call() == ONECAT_OK, "recording");
    REQUIRE(cudaStreamEndCapture(cs, &graph) == cudaSuccess, "end of capture");
    REQUIRE(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "graph");
    REQUIRE(cudaGraphLaunch(exec, cs) == cudaSuccess, "replay");
    REQUIRE(cudaStreamSynchronize(cs) == cudaSuccess, "replay");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  } else {
    REQUIRE(call() == ONECAT_OK, "the call");
    REQUIRE(cudaStreamSynchronize(cs) == cudaSuccess, "the copy");
  }
  for (size_t i = 0; i < arrays.size(); ++i) {
    Array& a = arrays[i];
    for (size_t s = 0; s < src.size(); ++s) {
      std::memcpy(&a.host[a.skip + dst[s] * a.bytes],
                  &a.host[a.skip + src[s] * a.bytes], a.bytes);
    }
    std::vector<char> got(a.host.size());
    REQUIRE(cudaMemcpy(got.data(), a.dev, got.size(), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            "download");
    size_t at = 0;
    while (at < got.size() && got[at] == a.host[at]) ++at;
    REQUIRE(at == got.size(),
            "array %zu with slots of %zu bytes: byte %zu of slot %zd is wrong",
            i, a.bytes, at % a.bytes,
            static_cast<ptrdiff_t>((at - a.skip) / a.bytes));
    cudaFree(a.dev);
  }
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::printf("no GPU: %s\n", onecat_last_error());
    return 77;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  // About what a state of Qwen4 has, and sizes around a piece of 32 KiB.
  std::vector<size_t> sizes = {3 * 10752, 262144, 16,    48,   40,
                               32768,     32784,  32752, 1000, 1048576};
  bool ok = true;
  for (bool recorded : {false, true}) {
    ok &= run(stream, sizes, 6, {4}, {1}, recorded);
    ok &= run(stream, sizes, 9, {5, 5, 7}, {0, 2, 1}, recorded);
  }
  std::vector<size_t> many;
  for (int i = 0; i < 300; ++i) many.push_back(16 * (1 + i * 37 % 700));
  std::vector<int32_t> src, dst;
  for (int s = 0; s < 40; ++s) {
    src.push_back(79 - s);
    dst.push_back(s);
  }
  ok &= run(stream, many, 80, src, dst, false);
  // Nothing to do, and what it does not take.
  ok &= onecat_copy_slots_async(nullptr, nullptr, 0, nullptr, nullptr, 0,
                                stream) == ONECAT_OK;
  void* none[1] = {nullptr};
  const size_t bytes[1] = {16};
  const int32_t zero[1] = {0}, one[1] = {1}, minus[1] = {-1};
  if (onecat_copy_slots_async(none, bytes, 1, zero, one, 1, stream) !=
          ONECAT_ERR_INVALID_ARG ||
      onecat_copy_slots_async(none, bytes, 1, minus, one, 1, stream) !=
          ONECAT_ERR_INVALID_ARG) {
    std::printf("[FAIL] a call without an array or slot went through\n");
    ok = false;
  }
  std::printf("%s\n", ok ? "[PASS] every slot is where it belongs"
                         : "[FAIL] test_copy_slots");
  onecat_session_destroy(sess);
  return ok ? 0 : 1;
}
