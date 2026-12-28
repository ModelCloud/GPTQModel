// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#include <cuda/annotated_ptr>
#endif

namespace {

#if defined(__HIP_PLATFORM_AMD__)
constexpr int kTiledGemvSplits = 8;
inline void check_tiled_gemv_launch() { NFX_HIP_CHECK(hipGetLastError()); }
#else
constexpr int kTiledGemvSplits = 16;
inline void check_tiled_gemv_launch() { NFX_CHECK(cudaGetLastError()); }
#endif

template <typename T>
struct alignas(8 * sizeof(T)) NfxEight {
  T value[8];
  __device__ T operator[](int i) const { return value[i]; }
};

// Each block covers 64 output columns and one K partition.
template <bool StreamWidePlanes>
__global__ void cutlass_tiled28_partial(const float* x, const uint16_t* high, const uint8_t* mid,
                                const uint8_t* tail, const int16_t* ids, int64_t correction_rows,
                                uint32_t exp_base, int k_tiles, int n_tiles, float* partials) {
#if !defined(__HIP_PLATFORM_AMD__)
  // A wide projection exceeds Ada L2. Favor the small mantissa-tail plane
  // on successive decode calls, and stream the two larger planes through.
  if constexpr (StreamWidePlanes) {
    high = cuda::associate_access_property(high, cuda::access_property::streaming{});
    mid = cuda::associate_access_property(mid, cuda::access_property::streaming{});
    tail = cuda::associate_access_property(tail, cuda::access_property::persisting{});
  }
#endif
  const int column_tile = blockIdx.x;
  const int split = blockIdx.y;
  const int column = (threadIdx.x % 8) * 8;
  const int row = threadIdx.x / 8;
  const auto* corrections = reinterpret_cast<const int8_t*>(ids + k_tiles * n_tiles * 32);
  float acc[8] = {};

  for (int tile = split; tile < k_tiles; tile += kTiledGemvSplits) {
    const int tile_id = tile * n_tiles + column_tile;
#pragma unroll
    for (int k = row; k < 64; k += 16) {
      const int offset = tile_id * 4096 + k * 64 + column;
#if defined(__HIP_PLATFORM_AMD__)
      using HighVector = uint16_t __attribute__((ext_vector_type(8)));
      using MidVector = uint8_t __attribute__((ext_vector_type(8)));
      const auto h = __builtin_nontemporal_load(reinterpret_cast<const HighVector*>(high + offset));
      const auto m = __builtin_nontemporal_load(reinterpret_cast<const MidVector*>(mid + offset));
#else
      const auto h = *reinterpret_cast<const NfxEight<uint16_t>*>(high + offset);
      const auto m = *reinterpret_cast<const NfxEight<uint8_t>*>(mid + offset);
#endif
      const uint32_t tails = *reinterpret_cast<const uint32_t*>(tail + offset / 2);
      const int id = ids[tile_id * 32 + (k / 8) * 4 + column / 16];
      const int valid_id = id >= 0 && id < correction_rows ? id : 0;
      const auto corr = *reinterpret_cast<const NfxEight<int8_t>*>(
          corrections + valid_id * 128 + (k % 8) * 16 + column % 16);
      const float activation = x[tile * 64 + k];
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const uint32_t upper = h[v];
        uint32_t bits = ((upper & 32768u) << 16) | ((upper & 32767u) << 12) |
                        (uint32_t(m[v]) << 4) | ((tails >> (4 * v)) & 15u);
        bits += (2 * exp_base + 16 * corr.value[v]) << 23;
        acc[v] = fmaf(activation, __uint_as_float(bits), acc[v]);
      }
    }
  }
  __shared__ float sums[16][64];
#pragma unroll
  for (int i = 0; i < 8; ++i) sums[row][column + i] = acc[i];
  __syncthreads();
  if (threadIdx.x < 64) {
    float sum = sums[0][threadIdx.x];
#pragma unroll
    for (int i = 1; i < 16; ++i) sum += sums[i][threadIdx.x];
    partials[(split * n_tiles + column_tile) * 64 + threadIdx.x] = sum;
  }
}

__global__ void cutlass_tiled28_finish(const float* partials, const float* bias, int n_cols, float* out) {
  const int n = blockIdx.x * 128 + threadIdx.x;
  float sum = partials[n];
#pragma unroll
  for (int i = 1; i < kTiledGemvSplits; ++i) sum += partials[i * n_cols + n];
  out[n] = bias ? sum + bias[n] : sum;
}

torch::Tensor nfx_tiled28_gemv(const torch::Tensor& x, const torch::Tensor& high,
                               const torch::Tensor& mid, const torch::Tensor& tail,
                               const torch::Tensor& outliers, int64_t base,
                               const std::optional<torch::Tensor>& bias) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 && x.is_contiguous() && !x.is_neg() &&
              x.dim() == 2 && x.size(0) == 1, "expected single-row FP32 CUDA input");
  auto check = [&](const torch::Tensor& t, torch::ScalarType dtype, size_t alignment) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype && t.is_contiguous() && !t.is_neg() &&
                reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0, "invalid tiled NF28 buffer");
  };
  check(high, torch::kUInt16, 16);
  check(mid, torch::kUInt8, 8);
  check(tail, torch::kUInt8, 4);
  check(outliers, torch::kInt32, 8);
  TORCH_CHECK(high.dim() == 2 && high.size(0) == x.size(1) &&
              (high.size(0) == 4096 || high.size(0) == 8192) &&
              (high.size(1) == 4096 || high.size(1) == 8192) &&
              mid.sizes() == high.sizes() && tail.dim() == 2 && tail.size(0) == high.size(0) &&
              tail.size(1) == high.size(1) / 2 && base >= 0 && base <= NF28_MAX_EXP_BASE, "invalid tiled NF28 layout");
  // 32 int16 IDs per tile followed by 128 signed bytes per correction row.
  const int k_tiles = high.size(0) / 64;
  const int n_cols = high.size(1);
  const int n_tiles = n_cols / 64;
  const int id_words = k_tiles * n_tiles * 16;
  TORCH_CHECK(outliers.dim() == 1 && outliers.numel() >= id_words + 32 &&
              (outliers.numel() - id_words) % 32 == 0, "invalid NF28 correction table");
  if (bias) {
    check(*bias, torch::kFloat32, 4);
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == n_cols, "invalid NF28 bias");
  }
  const c10::cuda::CUDAGuard guard(x.device());
  auto partials = torch::empty({kTiledGemvSplits, n_cols}, x.options());
  auto out = torch::empty({1, n_cols}, x.options());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const auto launch_partial = [&](auto kernel) {
    kernel<<<dim3(n_tiles, kTiledGemvSplits), 128, 0, stream>>>(
        x.data_ptr<float>(), high.data_ptr<uint16_t>(), mid.data_ptr<uint8_t>(), tail.data_ptr<uint8_t>(),
        reinterpret_cast<const int16_t*>(outliers.data_ptr<int32_t>()), (outliers.numel() - id_words) / 32,
        static_cast<uint32_t>(base), k_tiles, n_tiles, partials.data_ptr<float>());
  };
  if (k_tiles == 64 && n_tiles == 64) launch_partial(cutlass_tiled28_partial<false>);
  else launch_partial(cutlass_tiled28_partial<true>);
  check_tiled_gemv_launch();
  cutlass_tiled28_finish<<<n_cols / 128, 128, 0, stream>>>(
      partials.data_ptr<float>(), bias ? bias->data_ptr<float>() : nullptr, n_cols, out.data_ptr<float>());
  check_tiled_gemv_launch();
  return out;
}

}  // namespace
