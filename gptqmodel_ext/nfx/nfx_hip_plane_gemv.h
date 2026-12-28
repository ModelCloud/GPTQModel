// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace {

template <typename T, int V>
struct alignas(V * sizeof(T)) HipPlaneValues {
  T values[V];
};

// Weight planes are K-major. Each lane reads V adjacent output columns.
template <int K, int N, int Columns, int V>
__global__ void cutlass_flat28_partial(const float* x, const uint16_t* high, const uint8_t* mid,
                               const uint8_t* tail, const uint32_t* outliers, int outlier_count,
                               unsigned base, int tag, float* partials) {
  constexpr int lanes = Columns / V;
  constexpr int rows = 128 / lanes;
  const int tile_column = blockIdx.x * Columns;
  const int column = tile_column + (threadIdx.x % lanes) * V;
  const int row = threadIdx.x / lanes;
  const int split = blockIdx.y;
  float acc[V] = {};
  for (int k = split * (K / 16) + row; k < (split + 1) * (K / 16); k += rows) {
    const int offset = k * N + column;
    using HighVector = uint16_t __attribute__((ext_vector_type(V)));
    using MidVector = uint8_t __attribute__((ext_vector_type(V)));
    const auto* hp = reinterpret_cast<const HighVector*>(high + offset);
    const auto* mp = reinterpret_cast<const MidVector*>(mid + offset);
    HighVector h;
    MidVector m;
    if constexpr (K == 4096 && N == 4096) {
      h = *hp;
      m = *mp;
    } else {
      // Stream the two largest planes, leaving cache capacity for tails and escapes.
      h = __builtin_nontemporal_load(hp);
      m = __builtin_nontemporal_load(mp);
    }
    const auto tails = *reinterpret_cast<const HipPlaneValues<uint8_t, V / 2>*>(tail + offset / 2);
    const float activation = x[k];
#pragma unroll
    for (int i = 0; i < V; ++i) {
      const unsigned upper = h[i];
      const unsigned low = (unsigned(m[i]) << 4) | ((tails.values[i / 2] >> (4 * (i % 2))) & 15u);
      unsigned bits = (((upper & 32768u) << 16) | ((upper & 32767u) << 12) | low) + (base << 24);
      const unsigned bank = upper - (static_cast<unsigned>(tag) & 65535u);
      if (tag >= 0 && bank <= static_cast<unsigned>(tag >> 16)) {
        const unsigned index = (bank << 12) | low;
        bits = index < outlier_count ? outliers[index] : 0;
      }
      acc[i] = fmaf(activation, __uint_as_float(bits), acc[i]);
    }
  }
  __shared__ float sums[rows][Columns];
#pragma unroll
  for (int i = 0; i < V; ++i) sums[row][(column - tile_column) + i] = acc[i];
  __syncthreads();
#pragma unroll
  for (int i = threadIdx.x; i < Columns; i += 128) {
    float sum = sums[0][i];
#pragma unroll
    for (int j = 1; j < rows; ++j) sum += sums[j][i];
    partials[split * N + tile_column + i] = sum;
  }
}

__global__ void cutlass_flat28_finish(const float* partials, const float* bias, int n_cols, float* out) {
  const int n = blockIdx.x * 128 + threadIdx.x;
  float sum = partials[n];
#pragma unroll
  for (int i = 1; i < 16; ++i) sum += partials[i * n_cols + n];
  out[n] = bias ? sum + bias[n] : sum;
}

template <int K, int N, int Columns, int V>
void launch_flat28(const torch::Tensor& x, const torch::Tensor& high, const torch::Tensor& mid,
                   const torch::Tensor& tail, const torch::Tensor& outliers, int base, int tag,
                   torch::Tensor& partials, hipStream_t stream) {
  cutlass_flat28_partial<K, N, Columns, V><<<dim3(N / Columns, 16), 128, 0, stream>>>(
      x.data_ptr<float>(), high.data_ptr<uint16_t>(), mid.data_ptr<uint8_t>(), tail.data_ptr<uint8_t>(),
      reinterpret_cast<const uint32_t*>(outliers.data_ptr<int32_t>()), outliers.numel(), base, tag,
      partials.data_ptr<float>());
}

torch::Tensor nfx_flat28_gemv(const torch::Tensor& x, const torch::Tensor& high,
                              const torch::Tensor& mid, const torch::Tensor& tail,
                              const torch::Tensor& outliers, int64_t base, int64_t tag,
                              const std::optional<torch::Tensor>& bias) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 && x.is_contiguous() && !x.is_neg() &&
              x.dim() == 2 && x.size(0) == 1 && (x.size(1) == 4096 || x.size(1) == 8192),
              "expected single-row FP32 input of width 4096 or 8192");
  auto check = [&](const torch::Tensor& t, torch::ScalarType dtype, size_t alignment) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype && t.is_contiguous() && !t.is_neg() &&
                reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0, "invalid flat NF28 buffer");
  };
  check(high, torch::kUInt16, 16);
  check(mid, torch::kUInt8, 8);
  check(tail, torch::kUInt8, 4);
  check(outliers, torch::kInt32, 4);
  TORCH_CHECK(high.dim() == 2 && high.size(0) == x.size(1) && (high.size(1) == 4096 || high.size(1) == 8192) &&
              mid.sizes() == high.sizes() && tail.dim() == 2 && tail.size(0) == x.size(1) && tail.size(1) == high.size(1) / 2 &&
              base >= 0 && base <= NF28_MAX_EXP_BASE && tag >= -1 && tag <= INT32_MAX &&
              (tag < 0 || ((tag & 65535) + (tag >> 16) <= 65535 &&
               (tag >> 16) == (std::max<int64_t>(outliers.numel(), 1) - 1) / 4096)),
              "invalid flat NF28 layout");
  TORCH_CHECK(outliers.dim() == 1 && outliers.numel() <= high.numel(), "invalid flat NF28 outlier table");
  if (bias) {
    check(*bias, torch::kFloat32, 4);
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == high.size(1), "invalid flat NF28 bias");
  }
  const c10::cuda::CUDAGuard guard(x.device());
  const int n = high.size(1);
  auto partials = torch::empty({16, n}, x.options());
  auto out = torch::empty({1, n}, x.options());
  const auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (x.size(1) == 4096 && n == 4096) {
    launch_flat28<4096, 4096, 256, 8>(x, high, mid, tail, outliers, base, tag, partials, stream);
  } else if (x.size(1) == 8192 && n == 8192) {
    launch_flat28<8192, 8192, 256, 4>(x, high, mid, tail, outliers, base, tag, partials, stream);
  } else if (x.size(1) == 4096) {
    launch_flat28<4096, 8192, 256, 4>(x, high, mid, tail, outliers, base, tag, partials, stream);
  } else {
    launch_flat28<8192, 4096, 128, 4>(x, high, mid, tail, outliers, base, tag, partials, stream);
  }
  NFX_HIP_CHECK(hipGetLastError());
  cutlass_flat28_finish<<<n / 128, 128, 0, stream>>>(partials.data_ptr<float>(), bias ? bias->data_ptr<float>() : nullptr, n,
                                        out.data_ptr<float>());
  NFX_HIP_CHECK(hipGetLastError());
  return out;
}
}  // namespace
