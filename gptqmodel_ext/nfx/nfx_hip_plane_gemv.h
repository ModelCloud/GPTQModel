// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace {

template <typename T>
struct alignas(8 * sizeof(T)) HipPlaneEight {
  T values[8];
};

// Weight planes are K-major. Each lane reads eight adjacent output columns.
__global__ void flat28_partial(const float* x, const uint16_t* high, const uint8_t* mid,
                               const uint8_t* tail, const uint32_t* outliers, int outlier_count,
                               unsigned base, int tag, float* partials) {
  const int tile_column = blockIdx.x * 256;
  const int column = tile_column + (threadIdx.x % 32) * 8;
  const int row = threadIdx.x / 32;
  const int split = blockIdx.y;
  float acc[8] = {};
  for (int k = split * 256 + row; k < (split + 1) * 256; k += 4) {
    const int offset = k * 4096 + column;
    const auto h = *reinterpret_cast<const HipPlaneEight<uint16_t>*>(high + offset);
    const auto m = *reinterpret_cast<const HipPlaneEight<uint8_t>*>(mid + offset);
    const uint32_t tails = *reinterpret_cast<const uint32_t*>(tail + offset / 2);
    const float activation = x[k];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned upper = h.values[i];
      const unsigned low = (unsigned(m.values[i]) << 4) | ((tails >> (4 * i)) & 15u);
      unsigned bits = (((upper & 32768u) << 16) | ((upper & 32767u) << 12) | low) + (base << 24);
      if (upper == static_cast<unsigned>(tag)) bits = low < outlier_count ? outliers[low] : 0;
      acc[i] = fmaf(activation, __uint_as_float(bits), acc[i]);
    }
  }
  __shared__ float sums[4][256];
#pragma unroll
  for (int i = 0; i < 8; ++i) sums[row][(column - tile_column) + i] = acc[i];
  __syncthreads();
#pragma unroll
  for (int i = threadIdx.x; i < 256; i += 128) {
    partials[split * 4096 + tile_column + i] = sums[0][i] + sums[1][i] + sums[2][i] + sums[3][i];
  }
}

__global__ void flat28_finish(const float* partials, const float* bias, float* out) {
  const int n = blockIdx.x * 128 + threadIdx.x;
  float sum = partials[n];
#pragma unroll
  for (int i = 1; i < 16; ++i) sum += partials[i * 4096 + n];
  out[n] = bias ? sum + bias[n] : sum;
}

torch::Tensor nfx_flat28_gemv(const torch::Tensor& x, const torch::Tensor& high,
                              const torch::Tensor& mid, const torch::Tensor& tail,
                              const torch::Tensor& outliers, int64_t base, int64_t tag,
                              const std::optional<torch::Tensor>& bias) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32 && x.is_contiguous() && !x.is_neg() &&
              x.dim() == 2 && x.size(0) == 1 && x.size(1) == 4096, "expected single-row FP32 input of width 4096");
  auto check = [&](const torch::Tensor& t, torch::ScalarType dtype, size_t alignment) {
    TORCH_CHECK(t.device() == x.device() && t.scalar_type() == dtype && t.is_contiguous() && !t.is_neg() &&
                reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0, "invalid flat NF28 buffer");
  };
  check(high, torch::kUInt16, 16);
  check(mid, torch::kUInt8, 8);
  check(tail, torch::kUInt8, 4);
  check(outliers, torch::kInt32, 4);
  TORCH_CHECK(high.dim() == 2 && high.size(0) == 4096 && high.size(1) == 4096 &&
              mid.sizes() == high.sizes() && tail.dim() == 2 && tail.size(0) == 4096 && tail.size(1) == 2048 &&
              base >= 0 && base <= NF28_MAX_EXP_BASE && tag >= -1 && tag <= 65535,
              "invalid flat NF28 layout");
  TORCH_CHECK(outliers.dim() == 1 && outliers.numel() <= 4096, "invalid flat NF28 outlier table");
  if (bias) {
    check(*bias, torch::kFloat32, 4);
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == 4096, "invalid flat NF28 bias");
  }
  const c10::cuda::CUDAGuard guard(x.device());
  auto partials = torch::empty({16, 4096}, x.options());
  auto out = torch::empty_like(x);
  const auto stream = c10::cuda::getCurrentCUDAStream().stream();
  flat28_partial<<<dim3(16, 16), 128, 0, stream>>>(
      x.data_ptr<float>(), high.data_ptr<uint16_t>(), mid.data_ptr<uint8_t>(), tail.data_ptr<uint8_t>(),
      reinterpret_cast<const uint32_t*>(outliers.data_ptr<int32_t>()), outliers.numel(), base, tag,
      partials.data_ptr<float>());
  NFX_HIP_CHECK(hipGetLastError());
  flat28_finish<<<32, 128, 0, stream>>>(partials.data_ptr<float>(), bias ? bias->data_ptr<float>() : nullptr,
                                        out.data_ptr<float>());
  NFX_HIP_CHECK(hipGetLastError());
  return out;
}
}  // namespace
