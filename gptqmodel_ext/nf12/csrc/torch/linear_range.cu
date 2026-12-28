// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#include "linear_range.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <nf12/format.cuh>

namespace nf12::torch_detail {
namespace {

constexpr int kThreads = 128;

__device__ double decode_value(const nf12_weight_t& weight, int64_t row, int64_t column) {
  const int64_t tile = (row / kSuperAtomRows) * (weight.k / kSuperAtomCols) + column / kSuperAtomCols;
  const auto* words = reinterpret_cast<const uint32_t*>(
      static_cast<const uint8_t*>(weight.packed) + tile * kSuperAtomBytes);
  const int atom = (column % kSuperAtomCols) / kAtomCols;
  const int lane = (row % 8) * 4 + (column % 8) / 2;
  const int slot = ((row % kAtomRows) / 8) * 2 + ((column % kAtomCols) / 8) * 4 + column % 2;
  const int low = (atom / 2 + 1) * kPlaneBytes / 4 + lane * 4 + 2 * (atom % 2);
  const Group group{words[lane * 4 + atom], words[low], words[low + 1]};
  uint32_t values[4];
  decode_group_any_lane(group, exp_base_x4(weight.exp_base),
                        static_cast<const uint4*>(weight.escapes), weight.num_escapes, values);
  const auto bits = static_cast<uint16_t>(values[slot / 2] >> (16 * (slot % 2)));
  return __bfloat162float(__ushort_as_bfloat16(bits));
}

__global__ void cutlass_repair_range(nf12_weight_t weight, const __nv_bfloat16* x, int64_t rows, int64_t ldx,
                             const __nv_bfloat16* bias, __nv_bfloat16* output) {
  const int64_t start = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t{gridDim.x} * blockDim.x;
  for (int64_t index = start; index < rows * weight.n; index += stride) {
    if (isfinite(__bfloat162float(output[index]))) continue;
    const int64_t row = index / weight.n;
    const int64_t column = index % weight.n;
    double sum = 0.0;
    for (int64_t k = 0; k < weight.k; ++k) {
      sum = fma(static_cast<double>(__bfloat162float(x[row * ldx + k])),
                decode_value(weight, column, k), sum);
    }
    output[index] = __double2bfloat16(sum + __bfloat162float(bias[column]));
  }
}

}  // namespace

cudaError_t repair_biased_linear_range(const nf12_weight_t& weight, const void* x,
                                      int64_t rows, int64_t ldx, const void* bias, void* output,
                                      cudaStream_t stream) {
  const int blocks = static_cast<int>(std::min<int64_t>(4096, (rows * weight.n + kThreads - 1) / kThreads));
  cutlass_repair_range<<<blocks, kThreads, 0, stream>>>(
      weight, static_cast<const __nv_bfloat16*>(x), rows, ldx,
      static_cast<const __nv_bfloat16*>(bias), static_cast<__nv_bfloat16*>(output));
  return cudaPeekAtLastError();
}

}  // namespace nf12::torch_detail
