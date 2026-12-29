// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace {

constexpr int kWideLanes = 32;
constexpr int kWideThreads = 256;
constexpr float kFP16Max = 65504.0f;

// The split and wide product share a range decision. Each output is written
// by exactly one lane group, and the first path initializes the accumulator.
__global__ void cutlass_mdbf_split_or_accumulate_kernel(
    const float* __restrict__ projection,
    const float* __restrict__ max_abs,
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env,
    float* __restrict__ output,
    __half* __restrict__ high, __half* __restrict__ low,
    int64_t projection_size, int64_t total, int64_t columns,
    int64_t rank, int64_t envelopes, bool first) {
  const bool use_split = max_abs[0] <= kFP16Max;
  const int64_t thread = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = thread; i < projection_size; i += stride) {
    const float value = use_split ? projection[i] : 0.0f;
    const __half hi = __float2half_rn(value);
    high[i] = hi;
    low[i] = __float2half_rn(value - __half2float(hi));
  }
  if (use_split) {
    if (first) {
      for (int64_t i = thread; i < total; i += stride) {
        output[i] = 0.0f;
      }
    }
    return;
  }

  // One group of 32 lanes reduces each output with a fixed FP32 tree.
  const int lane = threadIdx.x % kWideLanes;
  constexpr int outputs_per_block = kWideThreads / kWideLanes;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * outputs_per_block +
                   threadIdx.x / kWideLanes;
       i < total; i += static_cast<int64_t>(gridDim.x) * outputs_per_block) {
    const int64_t row = i / columns;
    const int64_t column = i % columns;
    float sum = 0.0f;
    for (int64_t r = lane; r < rank; r += kWideLanes) {
      float amplitude = 0.0f;
      for (int64_t e = 0; e < envelopes; ++e) {
        amplitude = fmaf(__half2float(row_env[column * envelopes + e]),
                         __half2float(rank_env[r * envelopes + e]), amplitude);
      }
      const int64_t factor = column * rank + r;
      const bool negative = ((signs[factor >> 3] >> (factor & 7)) & 1) != 0;
      sum = fmaf(projection[row * rank + r], negative ? -amplitude : amplitude, sum);
    }
    for (int step = kWideLanes / 2; step > 0; step >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
      sum += __shfl_down(sum, step, kWideLanes);
#else
      sum += __shfl_down_sync(0xffffffffu, sum, step, kWideLanes);
#endif
    }
    if (lane == 0) {
      output[i] = first ? sum : output[i] + sum;
    }
  }
}

}  // namespace
