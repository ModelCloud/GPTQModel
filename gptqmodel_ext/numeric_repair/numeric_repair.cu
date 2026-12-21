// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
using __nv_bfloat16 = __hip_bfloat16;

// HIP has no double-to-half conversion intrinsic. Convert directly from double
// to _Float16 so the repair epilogue rounds once, as CUDA's __double2half does.
static __device__ __forceinline__ __half __double2half(double value) {
  return __half(__half_raw{static_cast<_Float16>(value)});
}
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>

#include "numeric_repair.h"

namespace gptqmodel::numeric_repair {
namespace {

constexpr int kThreads = 256;
constexpr int64_t kMaxBlocks = 65535;

template <typename T>
__device__ __forceinline__ float load_float_value(const T* ptr) {
  if constexpr (std::is_same_v<T, float>) {
    return *ptr;
  } else if constexpr (std::is_same_v<T, __half>) {
    return __half2float(*ptr);
  } else {
    return __bfloat162float(*ptr);
  }
}

template <typename T>
__device__ __forceinline__ double load_double_value(const T* ptr) {
  return static_cast<double>(load_float_value(ptr));
}

__device__ __forceinline__ double load_kind_double(
    const void* ptr, int kind, int64_t index) {
  if (kind == 0) {
    return static_cast<double>(static_cast<const float*>(ptr)[index]);
  }
  if (kind == 1) {
    return static_cast<double>(
        __half2float(static_cast<const __half*>(ptr)[index]));
  }
  return static_cast<double>(
      __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[index]));
}

template <typename T>
__device__ __forceinline__ void store_float(T* destination, float value) {
  if constexpr (std::is_same_v<T, __half>) {
    *destination = __float2half(value);
  } else {
    *destination = __float2bfloat16(value);
  }
}

template <typename T>
__device__ __forceinline__ void store_double(T* destination, double value) {
  if constexpr (std::is_same_v<T, __half>) {
    *destination = __double2half(value);
  } else {
    *destination = __double2bfloat16(value);
  }
}

template <typename OutputT>
__global__ void cast_repair_linear_output_kernel(
    const float* src,
    OutputT* dst,
    const OutputT* x,
    const void* weight,
    const void* bias,
    int64_t rows,
    int64_t out_features,
    int64_t in_features,
    int64_t src_stride_r,
    int64_t src_stride_c,
    int64_t dst_stride_r,
    int64_t dst_stride_c,
    int64_t x_stride_r,
    int64_t x_stride_k,
    int64_t w_stride_k,
    int64_t w_stride_n,
    int64_t bias_stride_r,
    int64_t bias_stride_n,
    int weight_kind,
    int bias_kind,
    bool has_bias) {
  for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
    for (int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         col < out_features;
         col += int64_t(blockDim.x) * gridDim.x) {
      const float src_value = src[row * src_stride_r + col * src_stride_c];
      OutputT* dst_ptr = dst + row * dst_stride_r + col * dst_stride_c;
      if (isfinite(src_value)) {
        store_float(dst_ptr, src_value);
        continue;
      }

      double acc = 0.0;
      double comp = 0.0;
      for (int64_t k = 0; k < in_features; ++k) {
        const double xv =
            load_double_value(x + row * x_stride_r + k * x_stride_k);
        const double wv = load_kind_double(
            weight, weight_kind, k * w_stride_k + col * w_stride_n);
        const double term = xv * wv;
        const double total_sum = acc + term;
        comp += fabs(acc) >= fabs(term)
                    ? (acc - total_sum) + term
                    : (term - total_sum) + acc;
        acc = total_sum;
      }
      if (has_bias) {
        const double bv = load_kind_double(
            bias, bias_kind, row * bias_stride_r + col * bias_stride_n);
        const double total_sum = acc + bv;
        comp += fabs(acc) >= fabs(bv)
                    ? (acc - total_sum) + bv
                    : (bv - total_sum) + acc;
        acc = total_sum;
      }
      store_double(dst_ptr, acc + comp);
    }
  }
}

int dtype_kind(at::ScalarType dtype, const char* name) {
  switch (dtype) {
    case at::kFloat:
      return 0;
    case at::kHalf:
      return 1;
    case at::kBFloat16:
      return 2;
    default:
      TORCH_CHECK(
          false, "numeric repair: unsupported ", name, " dtype ", dtype);
  }
}

}  // namespace

at::Tensor cast_repair_linear_output(
    const at::Tensor& src,
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias) {
  TORCH_CHECK(src.is_cuda(), "numeric repair: src must be a CUDA tensor");
  TORCH_CHECK(x.is_cuda(), "numeric repair: x must be a CUDA tensor");
  TORCH_CHECK(weight.is_cuda(), "numeric repair: weight must be a CUDA tensor");
  TORCH_CHECK(
      src.device() == x.device() && weight.device() == x.device(),
      "numeric repair: all tensors must share one device");
  TORCH_CHECK(
      src.dim() == 2 && x.dim() == 2 && weight.dim() == 2,
      "numeric repair: src, x and weight must be 2-D");
  TORCH_CHECK(
      src.scalar_type() == at::kFloat,
      "numeric repair: src must be float32");
  TORCH_CHECK(
      x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
      "numeric repair: x must be float16 or bfloat16");
  TORCH_CHECK(
      weight.size(0) == x.size(1) && weight.size(1) == src.size(1),
      "numeric repair: incompatible src, x and weight shapes");

  const int64_t rows = src.size(0);
  const int64_t out_features = src.size(1);
  const int64_t in_features = x.size(1);
  const auto out_options = src.options().dtype(x.scalar_type());
  if (rows == 0 || out_features == 0) {
    return at::empty_like(src, out_options);
  }

  at::Tensor out = at::empty_like(src, out_options);
  const bool has_bias = bias.has_value();
  const void* bias_ptr = nullptr;
  int bias_kind = 0;
  int64_t bias_stride_r = 0;
  int64_t bias_stride_n = 0;
  if (has_bias) {
    TORCH_CHECK(
        bias->is_cuda() && bias->device() == x.device(),
        "numeric repair: bias must be on the same device");
    TORCH_CHECK(
        bias->scalar_type() == at::kFloat || bias->scalar_type() == at::kHalf ||
            bias->scalar_type() == at::kBFloat16,
        "numeric repair: unsupported bias dtype");
    const bool bias_matches_src =
        bias->dim() == 2 && bias->size(0) == rows &&
        bias->size(1) == out_features;
    TORCH_CHECK(
        bias->dim() == 1 || bias_matches_src,
        "numeric repair: bias must be 1-D or match the output shape");
    if (bias->dim() == 1) {
      TORCH_CHECK(
          bias->size(0) == out_features,
          "numeric repair: bias width does not match the output");
      bias_stride_r = 0;
      bias_stride_n = bias->stride(0);
    } else {
      bias_stride_r = bias->stride(0);
      bias_stride_n = bias->stride(1);
    }
    bias_ptr = bias->data_ptr();
    bias_kind = dtype_kind(bias->scalar_type(), "bias");
  }

  const int weight_kind = dtype_kind(weight.scalar_type(), "weight");
  const int64_t column_blocks = (out_features + kThreads - 1) / kThreads;
  const dim3 grid(
      static_cast<unsigned int>(std::min(column_blocks, kMaxBlocks)),
      static_cast<unsigned int>(std::min(rows, kMaxBlocks)));

  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == at::kHalf) {
    cast_repair_linear_output_kernel<__half><<<grid, kThreads, 0, stream>>>(
        src.data_ptr<float>(),
        reinterpret_cast<__half*>(out.data_ptr()),
        reinterpret_cast<const __half*>(x.data_ptr()),
        weight.data_ptr(),
        bias_ptr,
        rows,
        out_features,
        in_features,
        src.stride(0),
        src.stride(1),
        out.stride(0),
        out.stride(1),
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        bias_stride_r,
        bias_stride_n,
        weight_kind,
        bias_kind,
        has_bias);
  } else {
    cast_repair_linear_output_kernel<__nv_bfloat16>
        <<<grid, kThreads, 0, stream>>>(
            src.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            weight.data_ptr(),
            bias_ptr,
            rows,
            out_features,
            in_features,
            src.stride(0),
            src.stride(1),
            out.stride(0),
            out.stride(1),
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            bias_stride_r,
            bias_stride_n,
            weight_kind,
            bias_kind,
            has_bias);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace gptqmodel::numeric_repair
