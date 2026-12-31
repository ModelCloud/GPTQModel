// SPDX-FileCopyrightText: 2026 AlpinDale and the dphnAI/sonar contributors
// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Swordfish: Blackwell (sm100/sm110) weight-quantized GEMM kernels.
// Vendored from https://github.com/dphnAI/sonar and used under the terms of
// the GNU Affero General Public License v3.0 or later. See LICENSE in this
// directory or /licenses/SWORDFISH at the project root for the full license.
//
// Packs a GPTQ int4 weight into the Swordfish ABI v1 block-linear layout
//. Reuses the Marlin repack kernel for the in-tile permutation, which ABI v1
// adopts verbatim, but writes each k16 x n64 tile directly into its
// (NB, KB, 512|1024) block instead of materializing a flat Marlin plane.
// AWQ-packed N-major words are transposed directly into the same blocks.
// Runs once at weight load.

#include <optional>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include "libtorch_stable/torch_utils.h"
#include "swordfish_abi.cuh"

// Defined in quantization/marlin/gptq_marlin_repack.cu (same extension).
torch::stable::Tensor gptq_marlin_repack_swordfish(
    torch::stable::Tensor& b_q_weight, torch::stable::Tensor& perm,
    int64_t size_k, int64_t size_n, int64_t num_bits, bool is_a_8bit);

namespace swordfish {

namespace {

// Direct AWQ 4-bit -> Swordfish block prepack. One CTA owns one 64 x 64
// output block: 512 threads stage the block's 64 x 8 N-major source words in
// shared memory, then each thread emits one output word. The nibble order
// undoes AWQ's [0, 2, 4, 6, 1, 3, 5, 7] column interleave and applies the
// Marlin pack order {0,2,4,6,1,3,5,7} consumed by ABI v1.
__global__ void cutlass_prepack_awq4_to_blocks(
    const int32_t* __restrict__ awq, int32_t* __restrict__ out,
    int64_t num_kb, int64_t size_n) {
  constexpr int kRowsPerBlock = kBlockK;
  constexpr int kWordsPerRow = kBlockN / 8;
  constexpr int kWords = kBlockInt32;
  constexpr int kUndoAwq4[8] = {0, 4, 1, 5, 2, 6, 3, 7};
  __shared__ int32_t tile[kWords];

  const int64_t nb = blockIdx.x;
  const int64_t kb = blockIdx.y;
  const int64_t awq_words_per_row = size_n / 8;
  for (int i = threadIdx.x; i < kWords; i += blockDim.x) {
    const int row = i / kWordsPerRow;
    const int word = i % kWordsPerRow;
    tile[i] =
        awq[(kb * kRowsPerBlock + row) * awq_words_per_row + nb * kWordsPerRow +
            word];
  }
  __syncthreads();

  for (int w = threadIdx.x; w < kWords; w += blockDim.x) {
    // w maps to the Marlin tile word layout: c = th_id * 4 + warp_id.
    const int tile_in_block = w / 128;
    const int c = w % 128;
    const int th_id = c / 4;
    const int warp_id = c % 4;
    const int tc_col = th_id / 4;
    const int tc_row = (th_id % 4) * 2;
    const int pos = kUndoAwq4[tc_col];
    const int shift = pos * 4;
    const int group0 = warp_id * 2;
    const int group1 = group0 + 1;
    const int row0 = tile_in_block * 16 + tc_row;
    const int row1 = row0 + 1;
    const int row2 = row0 + 8;
    const int row3 = row0 + 9;
    const uint32_t v0 = (tile[row0 * kWordsPerRow + group0] >> shift) & 0xF;
    const uint32_t v1 = (tile[row2 * kWordsPerRow + group0] >> shift) & 0xF;
    const uint32_t v2 = (tile[row0 * kWordsPerRow + group1] >> shift) & 0xF;
    const uint32_t v3 = (tile[row2 * kWordsPerRow + group1] >> shift) & 0xF;
    const uint32_t v4 = (tile[row1 * kWordsPerRow + group0] >> shift) & 0xF;
    const uint32_t v5 = (tile[row3 * kWordsPerRow + group0] >> shift) & 0xF;
    const uint32_t v6 = (tile[row1 * kWordsPerRow + group1] >> shift) & 0xF;
    const uint32_t res = v0 | (v1 << 4) | (v2 << 8) | (v3 << 12) |
                         (v4 << 16) | (v5 << 20) | (v6 << 24) |
                         ((tile[row3 * kWordsPerRow + group1] >> shift) & 0xFu)
                             << 28;
    out[(nb * num_kb + kb) * kWords + w] = static_cast<int32_t>(res);
  }
}

}  // namespace

torch::stable::Tensor swordfish_prepack_B(
    torch::stable::Tensor& b_q_weight,
    std::optional<torch::stable::Tensor> const& perm, int64_t size_k,
    int64_t size_n, int64_t num_bits) {
  STD_TORCH_CHECK(shape_ok(size_k, size_n), "swordfish ABI v1 requires K % ",
                  kBlockK, " == 0 and N % ", kBlockN, " == 0; got K=", size_k,
                  " N=", size_n, " (v1 tail policy: reject)");
  STD_TORCH_CHECK(num_bits == 4 || num_bits == 8,
                  "swordfish supports 4-bit and 8-bit weights");

  const int32_t device_index = b_q_weight.get_device_index();
  torch::stable::accelerator::DeviceGuard device_guard(device_index);
  const cudaStream_t stream = get_current_cuda_stream(device_index);

  // The Marlin in-tile permutation writes directly into the Swordfish block
  // layout. A non-empty perm applies the act_order row sort (g_idx argsort).
  torch::stable::Tensor perm_t =
      perm.has_value()
          ? *perm
          : torch::stable::empty({0}, torch::headeronly::ScalarType::Int,
                                 std::nullopt, b_q_weight.device());
  return gptq_marlin_repack_swordfish(
      b_q_weight, perm_t, size_k, size_n, num_bits, /*is_a_8bit=*/false);
}

torch::stable::Tensor swordfish_prepack_awq_B(
    torch::stable::Tensor& b_q_weight, int64_t size_k, int64_t size_n,
    int64_t num_bits) {
  STD_TORCH_CHECK(shape_ok(size_k, size_n), "swordfish ABI v1 requires K % ",
                  kBlockK, " == 0 and N % ", kBlockN, " == 0; got K=", size_k,
                  " N=", size_n, " (v1 tail policy: reject)");
  STD_TORCH_CHECK(num_bits == 4,
                  "swordfish AWQ prepack supports 4-bit weights, got ",
                  num_bits);
  STD_TORCH_CHECK(b_q_weight.dim() == 2, "b_q_weight must be 2-D");
  STD_TORCH_CHECK(b_q_weight.size(0) == size_k && b_q_weight.size(1) == size_n / 8,
                  "b_q_weight shape must be (K, N / 8) for 4-bit AWQ; got ",
                  b_q_weight.size(0), " x ", b_q_weight.size(1));
  STD_TORCH_CHECK(b_q_weight.is_cuda(), "b_q_weight is not on GPU");
  STD_TORCH_CHECK(b_q_weight.is_contiguous(), "b_q_weight is not contiguous");
  STD_TORCH_CHECK(
      b_q_weight.scalar_type() == torch::headeronly::ScalarType::Int,
      "b_q_weight type is not kInt");

  const int32_t device_index = b_q_weight.get_device_index();
  torch::stable::accelerator::DeviceGuard device_guard(device_index);
  const cudaStream_t stream = get_current_cuda_stream(device_index);

  const int64_t nb = num_blocks_n(size_n);
  const int64_t kb = num_blocks_k(size_k);
  torch::stable::Tensor out =
      torch::stable::empty({nb, kb, kBlockInt32},
                           torch::headeronly::ScalarType::Int, std::nullopt,
                           b_q_weight.device());
  dim3 grid(nb, kb);
  cutlass_prepack_awq4_to_blocks<<<grid, kBlockInt32, 0, stream>>>(
      reinterpret_cast<const int32_t*>(b_q_weight.const_data_ptr()),
      reinterpret_cast<int32_t*>(out.mutable_data_ptr()), kb, size_n);

  return out;
}

}  // namespace swordfish

STABLE_TORCH_LIBRARY_IMPL(gptqmodel_swordfish, CUDA, m) {
  m.impl("swordfish_prepack_B", TORCH_BOX(&swordfish::swordfish_prepack_B));
  m.impl("swordfish_prepack_awq_B",
         TORCH_BOX(&swordfish::swordfish_prepack_awq_B));
}
