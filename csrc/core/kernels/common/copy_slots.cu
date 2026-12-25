// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_copy_slots_async: slots of many arrays copied in one launch.
//
// The recurrent state of a sequence lies in some 70 to 90 arrays, two or more a
// layer, with a slot for every sequence. Copying a slot array by array takes
// that many commands, about 1 ms of the launching thread in front of the first
// kernel of every follow-up turn, while the bytes themselves take the GPU less
// than 0.1 ms.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "onecat/runtime.h"
#include "runtime/internal.hpp"

namespace {

constexpr int kMaxArrays = 128;  // of a launch, as its slots
constexpr int kMaxSlots = 32;
constexpr int kThreads = 256;
constexpr int kLoads = 8;  // of a thread on their way together
constexpr size_t kWord = sizeof(uint4);
constexpr uint32_t kPiece = kThreads * kLoads;  // words a block copies

struct CopySlotsArgs {
  uint4* array[kMaxArrays];
  uint32_t words[kMaxArrays];  // of a slot
  uint32_t end[kMaxArrays];    // pieces of a slot in the arrays up to this one
  int32_t src[kMaxSlots];
  int32_t dst[kMaxSlots];
  int32_t arrays;
};

// Block x copies piece x of slot y.
__global__ __launch_bounds__(kThreads) void copy_slots_kernel(
    const __grid_constant__ CopySlotsArgs a) {
  const uint32_t piece = blockIdx.x;
  int at = 0, last = a.arrays - 1;
  while (at < last) {
    const int mid = (at + last) >> 1;
    if (piece < a.end[mid]) {
      last = mid;
    } else {
      at = mid + 1;
    }
  }
  const uint32_t words = a.words[at];
  const uint32_t first =
      (piece - (at > 0 ? a.end[at - 1] : 0u)) * kPiece + threadIdx.x;
  uint4* const array = a.array[at];
  const uint4* const src =
      array + static_cast<size_t>(a.src[blockIdx.y]) * words + first;
  uint4* const dst =
      array + static_cast<size_t>(a.dst[blockIdx.y]) * words + first;
  uint4 v[kLoads];
#pragma unroll
  for (int i = 0; i < kLoads; ++i) {
    if (first + i * kThreads < words) v[i] = src[i * kThreads];
  }
#pragma unroll
  for (int i = 0; i < kLoads; ++i) {
    if (first + i * kThreads < words) dst[i * kThreads] = v[i];
  }
}

}  // namespace

extern "C" OnecatStatus onecat_copy_slots_async(
    void* const* arrays, const size_t* slot_bytes, int32_t num_arrays,
    const int32_t* src_slots, const int32_t* dst_slots, int32_t num_slots,
    OnecatStream stream) {
  if (num_arrays <= 0 || num_slots <= 0) return ONECAT_OK;
  if (!arrays || !slot_bytes || !src_slots || !dst_slots) {
    onecat::detail::set_last_error("onecat_copy_slots_async: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  for (int s = 0; s < num_slots; ++s) {
    if (src_slots[s] < 0 || dst_slots[s] < 0) {
      onecat::detail::set_last_error("onecat_copy_slots_async: negative slot");
      return ONECAT_ERR_INVALID_ARG;
    }
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);

  CopySlotsArgs a{};
  const auto launch = [&]() -> OnecatStatus {
    for (int s = 0; s < num_slots && a.arrays > 0; s += kMaxSlots) {
      const int n = std::min(num_slots - s, kMaxSlots);
      std::copy_n(src_slots + s, n, a.src);
      std::copy_n(dst_slots + s, n, a.dst);
      copy_slots_kernel<<<dim3(a.end[a.arrays - 1], n), kThreads, 0, cs>>>(a);
      ONECAT_CUDA_CHECK(cudaGetLastError());
    }
    a.arrays = 0;
    return ONECAT_OK;
  };
  for (int i = 0; i < num_arrays; ++i) {
    const size_t bytes = slot_bytes[i];
    if (bytes == 0) continue;
    if (!arrays[i]) {
      onecat::detail::set_last_error("onecat_copy_slots_async: null array");
      return ONECAT_ERR_INVALID_ARG;
    }
    if (bytes % kWord != 0 ||
        reinterpret_cast<uintptr_t>(arrays[i]) % kWord != 0 ||
        bytes / kWord > UINT32_MAX) {
      // Not in whole words: by itself.
      auto* const base = static_cast<char*>(arrays[i]);
      for (int s = 0; s < num_slots; ++s) {
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(base + dst_slots[s] * bytes,
                                          base + src_slots[s] * bytes, bytes,
                                          cudaMemcpyDeviceToDevice, cs));
      }
      continue;
    }
    const uint32_t words = static_cast<uint32_t>(bytes / kWord);
    const uint32_t before = a.arrays > 0 ? a.end[a.arrays - 1] : 0u;
    a.array[a.arrays] = static_cast<uint4*>(arrays[i]);
    a.words[a.arrays] = words;
    a.end[a.arrays] = before + (words + kPiece - 1) / kPiece;
    if (++a.arrays == kMaxArrays) {
      const OnecatStatus st = launch();
      if (st != ONECAT_OK) return st;
    }
  }
  return launch();
}
