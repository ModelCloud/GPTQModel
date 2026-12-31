// SPDX-FileCopyrightText: Microsoft Corporation
// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0 AND MIT
// Contact: qubitium@modelcloud.ai, x.com/qubitium
//
// VPTQ CUDA inference kernels for packed-weight dequantization and linear.
//
// Algorithm reference: https://github.com/microsoft/VPTQ (MIT licensed),
// "VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language
// Models" (https://arxiv.org/abs/2409.17066). The vectorized GEMV mapping is
// adapted from the reference CUDA implementation; the kernels below adapt it
// to GPT-QModel's packed checkpoint layout and inference features.

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <ATen/ops/_assert_async.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <algorithm>
#include <limits>
#include <type_traits>

#include "vptq.h"

namespace gptqmodel::vptq {
namespace {

constexpr int kThreads = 256;

template <typename scalar_t>
__device__ __forceinline__ float load_float(const scalar_t* p, int64_t i) {
  return static_cast<float>(p[i]);
}

template <typename scalar_t>
__device__ __forceinline__ float load_bias(const void* bias, bool bias_is_fp32, int row) {
  if (bias_is_fp32) return load_float(static_cast<const float*>(bias), row);
  return load_float(static_cast<const scalar_t*>(bias), row);
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t rounded(float v) {
  return static_cast<scalar_t>(v);
}

template <typename T>
__device__ __forceinline__ float reconstructed_rounding(float value) {
  float narrow = static_cast<float>(rounded<T>(value));
  if constexpr (std::is_same_v<T, c10::Half>) {
    if (isfinite(value) && !isfinite(narrow)) return value;
  }
  return narrow;
}

template <typename weight_t>
__device__ __forceinline__ float reconstructed_weight(
    int row,
    int channel,
    const int32_t* indices,
    const weight_t* centroids,
    const weight_t* res_centroids,
    const int32_t* outlier_indices,
    const weight_t* outlier_centroids,
    const int32_t* inverse_perm,
    const weight_t* weight_scale,
    const weight_t* weight_bias,
    int group_size,
    int in_features,
    int out_features,
    int vector_len,
    int outlier_size,
    int outlier_vector_len,
    int num_centroids,
    int num_res_centroids,
    int index_bits,
    int res_bits,
    int norm_dim,
    int packed_words,
    int outlier_num_indices,
    int num_indices,
    bool has_residual,
    bool has_outlier,
    bool has_perm,
    bool has_norm) {
  const int qchannel = has_perm ? inverse_perm[channel] : channel;
  const int qrow = row;
  float value = 0.0f;
  if (has_outlier && qchannel < outlier_size) {
    const int vector = qrow / outlier_vector_len;
    const int component = qrow % outlier_vector_len;
    const int code = outlier_indices[static_cast<int64_t>(vector) * outlier_size + qchannel];
    value = load_float(outlier_centroids, static_cast<int64_t>(code) * outlier_vector_len + component);
  } else {
    const int main_channel = qchannel - (has_outlier ? outlier_size : 0);
    const int group = main_channel / group_size;
    const int within_group = main_channel - group * group_size;
    const int vector = qrow / vector_len;
    const int component = qrow % vector_len;
    const int64_t packed_row = (static_cast<int64_t>(group) * num_indices + vector) * packed_words;
    const int bits_per_index = index_bits + res_bits;
    const int64_t bit = static_cast<int64_t>(within_group) * bits_per_index;
    const int word = bit >> 5;
    const int shift = bit & 31;
    const uint64_t lo = static_cast<uint32_t>(indices[packed_row + word]);
    const uint64_t hi = word + 1 < packed_words
        ? static_cast<uint32_t>(indices[packed_row + word + 1])
        : 0ULL;
    const uint64_t merged = (lo | (hi << 32)) >> shift;
    const uint32_t mask = bits_per_index == 32 ? 0xffffffffu : ((1u << bits_per_index) - 1u);
    const uint32_t packed_index = static_cast<uint32_t>(merged) & mask;
    const uint32_t main_mask = index_bits == 32 ? 0xffffffffu : ((1u << index_bits) - 1u);
    const uint32_t main_index = packed_index & main_mask;
    value = load_float(centroids, (static_cast<int64_t>(group) * num_centroids + main_index) * vector_len + component);
    if (has_residual) {
      const uint32_t res_mask = res_bits == 32 ? 0xffffffffu : ((1u << res_bits) - 1u);
      const uint32_t residual_index = (packed_index >> index_bits) & res_mask;
      const float residual = load_float(res_centroids, (static_cast<int64_t>(group) * num_res_centroids + residual_index) * vector_len + component);
      value = value + residual;
    }
  }

  if (has_norm) {
    const int norm_index = norm_dim == 0 ? channel : row;
    const float scale = load_float(weight_scale, norm_index);
    const float bias = load_float(weight_bias, norm_index);
    value = value * scale;
    value = value + bias;
  }
  return value;
}

template <typename scalar_t, typename weight_t, bool PreserveHalfRange>
__global__ void cutlass_vptq_dequantize_kernel(
    scalar_t* output,
    const int32_t* indices,
    const weight_t* centroids,
    const weight_t* res_centroids,
    const int32_t* outlier_indices,
    const weight_t* outlier_centroids,
    const int32_t* inverse_perm,
    const weight_t* weight_scale,
    const weight_t* weight_bias,
    int group_size,
    int in_features,
    int out_features,
    int vector_len,
    int outlier_size,
    int outlier_vector_len,
    int num_centroids,
    int num_res_centroids,
    int index_bits,
    int res_bits,
    int norm_dim,
    int packed_words,
    int outlier_num_indices,
    int num_indices,
    bool has_residual,
    bool has_outlier,
    bool has_perm,
    bool has_norm,
    int row_start,
    int output_rows) {
  const int64_t total = static_cast<int64_t>(output_rows) * in_features;
  for (int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int local_row = linear / in_features;
    const int row = row_start + local_row;
    const int channel = linear - static_cast<int64_t>(local_row) * in_features;
    float w = reconstructed_weight<weight_t>(
        row, channel, indices, centroids, res_centroids, outlier_indices,
        outlier_centroids, inverse_perm, weight_scale, weight_bias,
        group_size, in_features, out_features, vector_len, outlier_size,
        outlier_vector_len, num_centroids, num_res_centroids, index_bits,
        res_bits, norm_dim, packed_words, outlier_num_indices, num_indices,
        has_residual, has_outlier, has_perm, has_norm);
    if constexpr (PreserveHalfRange) {
      w = reconstructed_rounding<weight_t>(w);
    }
    output[linear] = rounded<scalar_t>(w);
  }
}

#if defined(GPTQMODEL_VPTQ_SPECIALIZE_BIAS)
constexpr bool kSpecializeBias = true;
#else
constexpr bool kSpecializeBias = false;
#endif

template <typename scalar_t, typename weight_t, bool MayHaveBias>
__global__ void cutlass_vptq_linear_kernel(
    const scalar_t* x,
    scalar_t* output,
    const int32_t* indices,
    const weight_t* centroids,
    const weight_t* res_centroids,
    const int32_t* outlier_indices,
    const weight_t* outlier_centroids,
    const int32_t* inverse_perm,
    const weight_t* weight_scale,
    const weight_t* weight_bias,
    const void* bias,
    int batch,
    int group_size,
    int in_features,
    int out_features,
    int vector_len,
    int outlier_size,
    int outlier_vector_len,
    int num_centroids,
    int num_res_centroids,
    int index_bits,
    int res_bits,
    int norm_dim,
    int packed_words,
    int outlier_num_indices,
    int num_indices,
    bool has_residual,
    bool has_outlier,
    bool has_perm,
    bool has_norm,
    bool bias_is_fp32) {
  const int linear = blockIdx.x;
  const int b = linear / out_features;
  const int row = linear - b * out_features;
  // BF16's short mantissa makes output rounding more sensitive to accumulation
  // order. Use FP64 accumulation there; FP16 and FP32 stay on the faster FP32
  // path.
  using acc_t = std::conditional_t<std::is_same_v<scalar_t, c10::BFloat16>, double, float>;
  acc_t sum = 0.0;
  for (int channel = threadIdx.x; channel < in_features; channel += blockDim.x) {
      const float decoded = reconstructed_weight<weight_t>(
          row, channel, indices, centroids, res_centroids, outlier_indices,
          outlier_centroids, inverse_perm, weight_scale, weight_bias,
          group_size, in_features, out_features, vector_len, outlier_size,
          outlier_vector_len, num_centroids, num_res_centroids, index_bits,
          res_bits, norm_dim, packed_words, outlier_num_indices, num_indices,
          has_residual, has_outlier, has_perm, has_norm);
      const float w = reconstructed_rounding<weight_t>(decoded);
      if constexpr (std::is_same_v<acc_t, double>) {
        sum = fma(
            static_cast<double>(load_float(x, static_cast<int64_t>(b) * in_features + channel)),
            static_cast<double>(w),
            sum);
      } else {
        sum = fmaf(load_float(x, static_cast<int64_t>(b) * in_features + channel), w, sum);
      }
  }
  // Reduce within each warp, then combine the warp totals. Bias is added
  // after the dot product, matching the reference linear operation.
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  __shared__ acc_t warp_sums[kThreads / 32];
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    acc_t total = threadIdx.x < (kThreads / 32) ? warp_sums[threadIdx.x] : 0.0;
    for (int offset = 16; offset > 0; offset >>= 1)
      total += __shfl_down_sync(0xffffffff, total, offset);
    if (threadIdx.x == 0) {
      if (MayHaveBias && (kSpecializeBias || bias != nullptr)) total += load_bias<scalar_t>(bias, bias_is_fp32, row);
      output[linear] = rounded<scalar_t>(static_cast<float>(total));
    }
  }
}

// Follow VPTQ's GEMV mapping: one CTA computes a whole output code vector,
// with each thread traversing input channels and accumulating all components.
// This decodes each packed index once for the vector instead of once per output.
template <typename scalar_t, typename weight_t, bool MayHaveBias>
__global__ void cutlass_vptq_linear_vec4_kernel(
    const scalar_t* x,
    scalar_t* output,
    const int32_t* indices,
    const weight_t* centroids,
    const weight_t* res_centroids,
    const int32_t* inverse_perm,
    const weight_t* weight_scale,
    const weight_t* weight_bias,
    const void* bias,
    int batch,
    int group_size,
    int in_features,
    int out_features,
    int outlier_size,
    int num_centroids,
    int num_res_centroids,
    int index_bits,
    int res_bits,
    int packed_words,
    int num_indices,
    int norm_dim,
    bool has_residual,
    bool has_perm,
    bool has_norm,
    bool bias_is_fp32) {
  const int b = blockIdx.y;
  const int first_row = blockIdx.x * 4;
  const int vector = first_row / 4;
  // Match the generic kernel: BF16's short mantissa makes the reduction
  // sensitive to accumulation order, so its partial sums stay in FP64. The
  // bias must be added to that wide sum, not to an FP32 partial sum that has
  // already discarded the low terms it is meant to cancel.
  using acc_t = std::conditional_t<std::is_same_v<scalar_t, c10::BFloat16>, double, float>;
  acc_t sums[4] = {0.0, 0.0, 0.0, 0.0};

  for (int channel = threadIdx.x; channel < in_features; channel += blockDim.x) {
    const int qchannel = has_perm ? inverse_perm[channel] : channel;
    if (qchannel < outlier_size) continue;  // Generic kernel handles outliers.
    const int main_channel = qchannel - outlier_size;
    const int group = main_channel / group_size;
    const int within_group = main_channel - group * group_size;
    const int64_t packed_row =
        (static_cast<int64_t>(group) * num_indices + vector) * packed_words;
    const int bits_per_index = index_bits + res_bits;
    const int64_t bit = static_cast<int64_t>(within_group) * bits_per_index;
    const int word = bit >> 5;
    const int shift = bit & 31;
    const uint64_t lo = static_cast<uint32_t>(indices[packed_row + word]);
    const uint64_t hi = word + 1 < packed_words
        ? static_cast<uint32_t>(indices[packed_row + word + 1])
        : 0ULL;
    const uint32_t mask = bits_per_index == 32
        ? 0xffffffffu
        : ((1u << bits_per_index) - 1u);
    const uint32_t packed_index = static_cast<uint32_t>((lo | (hi << 32)) >> shift) & mask;
    const uint32_t main_mask = index_bits == 32 ? 0xffffffffu : ((1u << index_bits) - 1u);
    const uint32_t res_mask = res_bits == 32 ? 0xffffffffu : ((1u << res_bits) - 1u);
    const uint32_t main_index = packed_index & main_mask;
    const uint32_t residual_index = has_residual
        ? ((packed_index >> index_bits) & res_mask)
        : 0;
    const float activation = load_float(x, static_cast<int64_t>(b) * in_features + channel);

#pragma unroll
    for (int component = 0; component < 4; ++component) {
      const int row = first_row + component;
      if (row >= out_features) continue;
      float weight = load_float(centroids,
          (static_cast<int64_t>(group) * num_centroids + main_index) * 4 + component);
      if (has_residual) {
        const float residual = load_float(res_centroids,
            (static_cast<int64_t>(group) * num_res_centroids + residual_index) * 4 + component);
        weight = weight + residual;
      }
      if (has_norm) {
        const int norm_index = norm_dim == 0 ? channel : row;
        weight = weight * load_float(weight_scale, norm_index);
        weight = weight + load_float(weight_bias, norm_index);
      }
      weight = reconstructed_rounding<weight_t>(weight);
      if constexpr (std::is_same_v<acc_t, double>) {
        sums[component] = fma(
            static_cast<double>(activation), static_cast<double>(weight), sums[component]);
      } else {
        sums[component] = fmaf(activation, weight, sums[component]);
      }
    }
  }

  __shared__ acc_t warp_sums[4][kThreads / 32];
#pragma unroll
  for (int component = 0; component < 4; ++component) {
    acc_t sum = sums[component];
    for (int offset = 16; offset > 0; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if ((threadIdx.x & 31) == 0)
      warp_sums[component][threadIdx.x >> 5] = sum;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
#pragma unroll
    for (int component = 0; component < 4; ++component) {
      acc_t total = threadIdx.x < (kThreads / 32)
          ? warp_sums[component][threadIdx.x]
          : acc_t(0.0);
      for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_down_sync(0xffffffff, total, offset);
      const int row = first_row + component;
      if (threadIdx.x == 0 && row < out_features) {
        if (MayHaveBias && (kSpecializeBias || bias != nullptr)) total += load_bias<scalar_t>(bias, bias_is_fp32, row);
        output[static_cast<int64_t>(b) * out_features + row] =
            rounded<scalar_t>(static_cast<float>(total));
      }
    }
  }
}

template <typename scalar_t, typename weight_t, bool PreserveHalfRange = false>
void launch_dequantize(
    at::Tensor& output, const at::Tensor& indices, const at::Tensor& centroids,
    const c10::optional<at::Tensor>& res_centroids,
    const c10::optional<at::Tensor>& outlier_indices,
    const c10::optional<at::Tensor>& outlier_centroids,
    const c10::optional<at::Tensor>& inverse_perm,
    const c10::optional<at::Tensor>& weight_scale,
    const c10::optional<at::Tensor>& weight_bias,
    int64_t group_size, int64_t in_features, int64_t out_features,
    int64_t vector_len, int64_t outlier_size, int64_t outlier_vector_len,
    int64_t num_centroids, int64_t num_res_centroids, int64_t index_bits,
    int64_t res_bits, int64_t norm_dim, int64_t row_start, int64_t output_rows) {
  const int64_t n = in_features * output_rows;
  const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
  cutlass_vptq_dequantize_kernel<scalar_t, weight_t, PreserveHalfRange>
      <<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      output.data_ptr<scalar_t>(), indices.data_ptr<int32_t>(),
      centroids.data_ptr<weight_t>(), res_centroids.has_value() ? res_centroids->data_ptr<weight_t>() : nullptr,
      outlier_indices.has_value() ? outlier_indices->data_ptr<int32_t>() : nullptr,
      outlier_centroids.has_value() ? outlier_centroids->data_ptr<weight_t>() : nullptr,
      inverse_perm.has_value() ? inverse_perm->data_ptr<int32_t>() : nullptr,
      weight_scale.has_value() ? weight_scale->data_ptr<weight_t>() : nullptr,
      weight_bias.has_value() ? weight_bias->data_ptr<weight_t>() : nullptr,
      group_size, in_features, out_features, vector_len, outlier_size,
      outlier_vector_len, num_centroids, num_res_centroids, index_bits,
      res_bits, norm_dim, indices.size(2), outlier_indices.has_value() ? outlier_indices->size(1) : 0,
      (out_features + vector_len - 1) / vector_len, res_centroids.has_value(),
      outlier_indices.has_value(), inverse_perm.has_value(), weight_scale.has_value(),
      static_cast<int>(row_start), static_cast<int>(output_rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t, typename weight_t, bool MayHaveBias>
void launch_linear(
    const at::Tensor& x, at::Tensor& output, const at::Tensor& indices,
    const at::Tensor& centroids, const c10::optional<at::Tensor>& res_centroids,
    const c10::optional<at::Tensor>& outlier_indices,
    const c10::optional<at::Tensor>& outlier_centroids,
    const c10::optional<at::Tensor>& inverse_perm,
    const c10::optional<at::Tensor>& weight_scale,
    const c10::optional<at::Tensor>& weight_bias,
    const c10::optional<at::Tensor>& bias, int64_t batch, int64_t group_size,
    int64_t in_features, int64_t out_features, int64_t vector_len,
    int64_t outlier_size, int64_t outlier_vector_len, int64_t num_centroids,
    int64_t num_res_centroids, int64_t index_bits, int64_t res_bits,
    int64_t norm_dim) {
  const bool bias_is_fp32 = MayHaveBias && bias.has_value() && bias->scalar_type() == at::kFloat;
  const void* bias_data = MayHaveBias && bias.has_value() ? bias->const_data_ptr() : nullptr;
  const bool vectorized = vector_len == 4 && !outlier_indices.has_value();
  if (vectorized) {
    const dim3 blocks((out_features + 3) / 4, batch);
    cutlass_vptq_linear_vec4_kernel<scalar_t, weight_t, MayHaveBias><<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), indices.data_ptr<int32_t>(),
      centroids.data_ptr<weight_t>(), res_centroids.has_value() ? res_centroids->data_ptr<weight_t>() : nullptr,
      inverse_perm.has_value() ? inverse_perm->data_ptr<int32_t>() : nullptr,
      weight_scale.has_value() ? weight_scale->data_ptr<weight_t>() : nullptr,
      weight_bias.has_value() ? weight_bias->data_ptr<weight_t>() : nullptr,
      bias_data, batch, group_size,
      in_features, out_features, outlier_size, num_centroids, num_res_centroids,
      index_bits, res_bits, indices.size(2),
      (out_features + vector_len - 1) / vector_len, norm_dim, res_centroids.has_value(),
      inverse_perm.has_value(), weight_scale.has_value(), bias_is_fp32);
  } else {
    const int64_t n = batch * out_features;
    const int blocks = static_cast<int>(n);
    cutlass_vptq_linear_kernel<scalar_t, weight_t, MayHaveBias><<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<scalar_t>(), output.data_ptr<scalar_t>(), indices.data_ptr<int32_t>(),
      centroids.data_ptr<weight_t>(), res_centroids.has_value() ? res_centroids->data_ptr<weight_t>() : nullptr,
      outlier_indices.has_value() ? outlier_indices->data_ptr<int32_t>() : nullptr,
      outlier_centroids.has_value() ? outlier_centroids->data_ptr<weight_t>() : nullptr,
      inverse_perm.has_value() ? inverse_perm->data_ptr<int32_t>() : nullptr,
      weight_scale.has_value() ? weight_scale->data_ptr<weight_t>() : nullptr,
      weight_bias.has_value() ? weight_bias->data_ptr<weight_t>() : nullptr,
      bias_data, batch, group_size,
      in_features, out_features, vector_len, outlier_size, outlier_vector_len,
      num_centroids, num_res_centroids, index_bits, res_bits, norm_dim,
      indices.size(2), outlier_indices.has_value() ? outlier_indices->size(1) : 0,
      (out_features + vector_len - 1) / vector_len, res_centroids.has_value(),
      outlier_indices.has_value(), inverse_perm.has_value(), weight_scale.has_value(),
      bias_is_fp32);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ void record_packed_bounds_error(int32_t* flag) {
  if (flag != nullptr) {
    atomicExch(flag, 1);
  } else {
    CUDA_KERNEL_ASSERT_MSG(false, "VPTQ CUDA packed index is outside the codebook range");
  }
}

__global__ void cutlass_check_index_vector_kernel(const int32_t* values, int64_t count, int64_t bound, bool permutation) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count) {
    const int32_t value = values[index];
    if (permutation) {
      CUDA_KERNEL_ASSERT_MSG(value >= 0 && value < bound,
                             "VPTQ CUDA inverse_perm is outside the feature range");
    } else {
      CUDA_KERNEL_ASSERT_MSG(value >= 0 && value < bound,
                             "VPTQ CUDA outlier index is outside the codebook range");
    }
  }
}

static void check_index_vector_on_stream(const at::Tensor& values, int64_t bound, bool permutation) {
  const int64_t count = values.numel();
  if (count == 0) return;
  const int64_t blocks = (count + kThreads - 1) / kThreads;
  cutlass_check_index_vector_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0,
                              at::cuda::getCurrentCUDAStream()>>>(
      values.data_ptr<int32_t>(), count, bound, permutation);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void cutlass_check_packed_indices_kernel(
    const int32_t* indices,
    int32_t* out_of_range,
    int main_channels,
    int group_size,
    int num_indices,
    int packed_words,
    int num_centroids,
    int num_res_centroids,
    int index_bits,
    int res_bits,
    bool check_main,
    bool check_res) {
  const int64_t total = static_cast<int64_t>(main_channels) * static_cast<int64_t>(num_indices);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int main_channel = static_cast<int>(idx % main_channels);
  const int vector = static_cast<int>(idx / main_channels);
  const int group = main_channel / group_size;
  const int within_group = main_channel - group * group_size;
  const int64_t packed_row = (static_cast<int64_t>(group) * num_indices + vector) * packed_words;
  const int bits_per_index = index_bits + res_bits;
  const int64_t bit = static_cast<int64_t>(within_group) * bits_per_index;
  const int word = bit >> 5;
  const int shift = bit & 31;
  const uint64_t lo = static_cast<uint32_t>(indices[packed_row + word]);
  const uint64_t hi = word + 1 < packed_words
      ? static_cast<uint32_t>(indices[packed_row + word + 1])
      : 0ULL;
  const uint64_t merged = (lo | (hi << 32)) >> shift;
  const uint32_t mask = bits_per_index == 32 ? 0xffffffffu : ((1u << bits_per_index) - 1u);
  const uint32_t packed_index = static_cast<uint32_t>(merged) & mask;
  if (check_main) {
    const uint32_t main_mask = index_bits == 32 ? 0xffffffffu : ((1u << index_bits) - 1u);
    const uint32_t main_index = packed_index & main_mask;
    if (main_index >= static_cast<uint32_t>(num_centroids)) {
      record_packed_bounds_error(out_of_range);
      return;
    }
  }
  if (check_res) {
    const uint32_t res_mask = res_bits == 32 ? 0xffffffffu : ((1u << res_bits) - 1u);
    const uint32_t residual_index = (packed_index >> index_bits) & res_mask;
    if (residual_index >= static_cast<uint32_t>(num_res_centroids)) {
      record_packed_bounds_error(out_of_range);
    }
  }
}

}  // namespace

// Outlier codes select a row of the outlier codebook. The quantizer bounds
// them, but a checkpoint is untrusted: reject out-of-range codes at the op
// entry before the kernel dereferences the table.
static void check_outlier_indices(const c10::optional<at::Tensor>& outlier_indices,
                                  const c10::optional<at::Tensor>& outlier_centroids,
                                  int64_t out_features,
                                  int64_t outlier_size,
                                  int64_t outlier_vector_len,
                                  bool device_checks) {
  if (!outlier_indices.has_value()) return;
  TORCH_CHECK(outlier_centroids.has_value() && outlier_vector_len > 0,
              "VPTQ CUDA outlier indices need an outlier codebook with positive vector_len");
  const int64_t expected_outlier_vectors =
      (out_features + outlier_vector_len - 1) / outlier_vector_len;
  const int64_t expected_outlier_indices = expected_outlier_vectors * outlier_size;
  TORCH_CHECK(outlier_indices->numel() >= expected_outlier_indices,
              "VPTQ CUDA outlier_indices has ", outlier_indices->numel(),
              " elements, need at least ", expected_outlier_indices);
  const int64_t count = outlier_centroids->numel() / outlier_vector_len;
  TORCH_CHECK(count > 0 && outlier_centroids->numel() >= count * outlier_vector_len,
              "VPTQ CUDA outlier codebook is empty");
  if (device_checks) {
    check_index_vector_on_stream(*outlier_indices, count, false);
    return;
  }
  const auto [min_index, max_index] = at::aminmax(*outlier_indices);
  const int64_t low = min_index.item<int64_t>();
  const int64_t high = max_index.item<int64_t>();
  TORCH_CHECK(low >= 0 && high < count,
              "VPTQ CUDA outlier index is outside [0, ", count, "): got min=", low,
              " max=", high);
}

static void check_packed_indices_bounds(
    const at::Tensor& indices,
    int64_t main_channels,
    int64_t group_size,
    int64_t expected_num_indices,
    int64_t num_centroids,
    int64_t num_res_centroids,
    int64_t index_bits,
    int64_t res_bits,
    bool device_checks) {
  if (main_channels <= 0 || expected_num_indices <= 0) return;
  const bool check_main =
      (index_bits == 32) || (static_cast<uint64_t>(num_centroids) < (1ULL << index_bits));
  const bool check_res =
      (res_bits > 0) &&
      ((res_bits == 32) || (static_cast<uint64_t>(num_res_centroids) < (1ULL << res_bits)));
  if (!check_main && !check_res) return;

  const int64_t total = main_channels * expected_num_indices;
  auto flag = device_checks ? at::Tensor() : at::zeros({1}, indices.options().dtype(at::kInt));
  const int64_t blocks = (total + kThreads - 1) / kThreads;
  cutlass_check_packed_indices_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0,
                                at::cuda::getCurrentCUDAStream()>>>(
      indices.data_ptr<int32_t>(),
      device_checks ? nullptr : flag.data_ptr<int32_t>(),
      static_cast<int>(main_channels),
      static_cast<int>(group_size),
      static_cast<int>(indices.size(1)),
      static_cast<int>(indices.size(2)),
      static_cast<int>(num_centroids),
      static_cast<int>(num_res_centroids),
      static_cast<int>(index_bits),
      static_cast<int>(res_bits),
      check_main,
      check_res);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (!device_checks) {
    TORCH_CHECK(flag.item<int32_t>() == 0,
                "VPTQ CUDA packed index is outside the codebook range");
  }
}

static void validate_vptq_inputs(
    const at::Tensor& indices,
    const at::Tensor& centroids,
    const c10::optional<at::Tensor>& res_centroids,
    const c10::optional<at::Tensor>& outlier_indices,
    const c10::optional<at::Tensor>& outlier_centroids,
    const c10::optional<at::Tensor>& inverse_perm,
    const c10::optional<at::Tensor>& weight_scale,
    const c10::optional<at::Tensor>& weight_bias,
    int64_t group_size,
    int64_t in_features,
    int64_t out_features,
    int64_t vector_len,
    int64_t outlier_size,
    int64_t outlier_vector_len,
    int64_t num_centroids,
    int64_t num_res_centroids,
    int64_t index_bits,
    int64_t res_bits,
    int64_t norm_dim, bool validate_on_device = false) {
  TORCH_CHECK(indices.is_cuda() && indices.is_contiguous() && indices.dim() == 3 &&
                  indices.scalar_type() == at::kInt,
              "VPTQ CUDA indices must be contiguous 3D int32 on CUDA");
  TORCH_CHECK(centroids.is_cuda() && centroids.device() == indices.device() &&
                  centroids.is_contiguous(),
              "VPTQ CUDA centroids must be contiguous and on the indices device");
  TORCH_CHECK(in_features > 0 && out_features > 0 && group_size > 0 && vector_len > 0,
              "VPTQ CUDA feature and group sizes must be positive");
  constexpr int64_t max_int = std::numeric_limits<int>::max();
  TORCH_CHECK(in_features <= max_int && out_features <= max_int &&
                  group_size <= max_int && vector_len <= max_int &&
                  outlier_vector_len >= 0 && outlier_vector_len <= max_int &&
                  indices.size(2) <= max_int,
              "VPTQ CUDA feature or stride metadata exceeds the kernel's integer range");
  TORCH_CHECK(num_centroids > 0 && num_centroids <= max_int,
              "VPTQ CUDA num_centroids is outside the kernel's integer range");
  TORCH_CHECK(index_bits >= 0 && index_bits <= 32 && res_bits >= 0 &&
                  res_bits <= 32 - index_bits && index_bits + res_bits > 0,
              "VPTQ CUDA packed-index metadata is invalid");
  TORCH_CHECK(outlier_size >= 0 && outlier_size <= in_features,
              "VPTQ CUDA outlier size is outside the input feature range");

  const int64_t main_channels = in_features - outlier_size;
  const int64_t expected_groups =
      main_channels > 0 ? (main_channels + group_size - 1) / group_size : 0;
  const int64_t expected_num_indices = (out_features + vector_len - 1) / vector_len;
  const int64_t expected_packed_words =
      (group_size * (index_bits + res_bits) + 31) / 32;

  TORCH_CHECK(indices.size(0) >= expected_groups,
              "VPTQ CUDA indices has ", indices.size(0), " groups, need at least ",
              expected_groups);
  TORCH_CHECK(indices.size(1) == expected_num_indices,
              "VPTQ CUDA indices must have exactly ", expected_num_indices,
              " output vectors per group, got ", indices.size(1));
  TORCH_CHECK(indices.size(2) >= expected_packed_words,
              "VPTQ CUDA packed-index rows are too short for the declared bit width");

  const int64_t groups = indices.size(0);
  TORCH_CHECK(centroids.numel() / (num_centroids * vector_len) >= groups,
              "VPTQ CUDA centroids does not cover all ", groups, " groups");

  const auto check_optional = [&](const c10::optional<at::Tensor>& tensor,
                                  const char* name,
                                  c10::optional<at::ScalarType> expected_dtype = c10::nullopt) {
    if (!tensor.has_value()) return;
    TORCH_CHECK(tensor->is_cuda() && tensor->device() == indices.device() && tensor->is_contiguous(),
                "VPTQ CUDA ", name, " must be contiguous and on the indices device");
    if (expected_dtype.has_value()) {
      TORCH_CHECK(tensor->scalar_type() == *expected_dtype,
                  "VPTQ CUDA ", name, " has an unexpected dtype");
    }
  };
  check_optional(res_centroids, "residual centroids", centroids.scalar_type());
  check_optional(outlier_indices, "outlier indices", at::kInt);
  check_optional(outlier_centroids, "outlier centroids", centroids.scalar_type());
  check_optional(inverse_perm, "inverse permutation", at::kInt);
  check_optional(weight_scale, "weight scale", centroids.scalar_type());
  check_optional(weight_bias, "weight bias", centroids.scalar_type());
  TORCH_CHECK(res_centroids.has_value() == (res_bits > 0),
              "VPTQ CUDA residual centroids and residual index bits must agree");
  TORCH_CHECK(outlier_indices.has_value() == outlier_centroids.has_value(),
              "VPTQ CUDA outlier indices and centroids must be provided together");
  TORCH_CHECK(weight_scale.has_value() == weight_bias.has_value(),
              "VPTQ CUDA normalization scale and bias must be provided together");
  TORCH_CHECK(outlier_indices.has_value() == (outlier_size > 0),
              "VPTQ CUDA outlier buffers and outlier size must agree");

  if (res_centroids.has_value()) {
    TORCH_CHECK(num_res_centroids > 0 && num_res_centroids <= max_int,
                "VPTQ CUDA num_res_centroids is outside the kernel's integer range");
    TORCH_CHECK(res_centroids->numel() / (num_res_centroids * vector_len) >= groups,
                "VPTQ CUDA residual centroids does not cover all ", groups, " groups");
  }

  if (weight_scale.has_value()) {
    TORCH_CHECK(norm_dim == 0 || norm_dim == 1,
                "VPTQ CUDA norm_dim must be 0 or 1, got ", norm_dim);
    const int64_t expected_norm = (norm_dim == 0) ? in_features : out_features;
    TORCH_CHECK(weight_scale->numel() >= expected_norm,
                "VPTQ CUDA weight_scale has ", weight_scale->numel(),
                " elements, need at least ", expected_norm);
    TORCH_CHECK(weight_bias->numel() >= expected_norm,
                "VPTQ CUDA weight_bias has ", weight_bias->numel(),
                " elements, need at least ", expected_norm);
  }

  // Check values on the stream before the kernel consumes them. Both a
  // prepared module and a graph can use asynchronous device assertions.
  const bool device_checks = validate_on_device ||
      at::cuda::currentStreamCaptureStatus() != at::cuda::CaptureStatus::None;
  if (inverse_perm.has_value()) {
    TORCH_CHECK(inverse_perm->numel() == in_features,
                "VPTQ CUDA inverse_perm must have ", in_features, " elements, got ",
                inverse_perm->numel());
    if (device_checks) {
      check_index_vector_on_stream(*inverse_perm, in_features, true);
    } else {
      const auto [min_index, max_index] = at::aminmax(*inverse_perm);
      const int64_t perm_min = min_index.item<int64_t>();
      const int64_t perm_max = max_index.item<int64_t>();
      TORCH_CHECK(perm_min >= 0 && perm_max < in_features,
                  "VPTQ CUDA inverse_perm is outside [0, ", in_features, "): got min=",
                  perm_min, " max=", perm_max);
    }
  }

  check_outlier_indices(outlier_indices, outlier_centroids, out_features,
                        outlier_size, outlier_vector_len, device_checks);
  check_packed_indices_bounds(indices, main_channels, group_size, expected_num_indices,
                              num_centroids, num_res_centroids, index_bits, res_bits, device_checks);
}

at::Tensor vptq_dequantize_cuda(
    const at::Tensor& indices, const at::Tensor& centroids,
    const c10::optional<at::Tensor>& res_centroids,
    const c10::optional<at::Tensor>& outlier_indices,
    const c10::optional<at::Tensor>& outlier_centroids,
    const c10::optional<at::Tensor>& inverse_perm,
    const c10::optional<at::Tensor>& weight_scale,
    const c10::optional<at::Tensor>& weight_bias, int64_t group_size,
    int64_t in_features, int64_t out_features, int64_t vector_len,
    int64_t outlier_size, int64_t outlier_vector_len, int64_t num_centroids,
    int64_t num_res_centroids, int64_t index_bits, int64_t res_bits,
    int64_t norm_dim, bool preserve_half_range, bool validate_on_device,
    c10::optional<at::ScalarType> out_dtype, int64_t index_start,
    int64_t index_end) {
  TORCH_CHECK(indices.is_cuda(), "VPTQ CUDA indices must be a CUDA tensor");
  c10::cuda::CUDAGuard guard(indices.device());
  validate_vptq_inputs(
      indices, centroids, res_centroids, outlier_indices, outlier_centroids,
      inverse_perm, weight_scale, weight_bias, group_size, in_features,
      out_features, vector_len, outlier_size, outlier_vector_len, num_centroids,
      num_res_centroids, index_bits, res_bits, norm_dim, validate_on_device);
  const int64_t num_indices = (out_features + vector_len - 1) / vector_len;
  const int64_t resolved_index_end = index_end < 0 ? num_indices : index_end;
  TORCH_CHECK(index_start >= 0 && index_start <= resolved_index_end &&
                  resolved_index_end <= num_indices,
              "VPTQ CUDA index range [", index_start, ", ", resolved_index_end,
              ") is outside [0, ", num_indices, ")");
  const int64_t row_start = std::min(out_features, index_start * vector_len);
  const int64_t row_end = std::min(out_features, resolved_index_end * vector_len);
  const int64_t output_rows = row_end - row_start;

  // preserve_half_range rounds each reconstructed codebook sum to the
  // codebook storage dtype (keeping finite FP16 overflow values wide) before
  // writing the requested output dtype. Without an explicit target the legacy
  // FP32 carrier is retained.
  const bool preserve_codebook_rounding = preserve_half_range;
  const auto target_dtype = out_dtype.has_value()
      ? *out_dtype
      : (preserve_codebook_rounding ? at::kFloat : centroids.scalar_type());
  TORCH_CHECK(
      target_dtype == at::kFloat || target_dtype == at::kHalf ||
          target_dtype == at::kBFloat16 || target_dtype == at::kDouble,
      "VPTQ CUDA dequantize output dtype must be a floating-point dtype");
  auto out = at::empty({output_rows, in_features}, centroids.options().dtype(target_dtype));
  if (output_rows == 0) {
    return out;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, centroids.scalar_type(), "vptq_dequantize", [&] {
    using weight_t = scalar_t;
    if constexpr (std::is_same_v<weight_t, c10::Half> || std::is_same_v<weight_t, c10::BFloat16>) {
      if (preserve_codebook_rounding) {
        // Round to the codebook dtype, then cast once to the requested output
        // dtype inside the kernel so no second full-size weight copy is staged.
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out.scalar_type(), "vptq_dequantize_out_rounded", [&] {
          launch_dequantize<scalar_t, weight_t, true>(out, indices, centroids, res_centroids,
              outlier_indices, outlier_centroids, inverse_perm, weight_scale, weight_bias,
              group_size, in_features, out_features, vector_len, outlier_size,
              outlier_vector_len, num_centroids, num_res_centroids, index_bits, res_bits, norm_dim,
              row_start, output_rows);
        });
        return;
      }
    }
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out.scalar_type(), "vptq_dequantize_out", [&] {
      launch_dequantize<scalar_t, weight_t>(out, indices, centroids, res_centroids,
          outlier_indices, outlier_centroids, inverse_perm, weight_scale, weight_bias,
          group_size, in_features, out_features, vector_len, outlier_size,
          outlier_vector_len, num_centroids, num_res_centroids, index_bits, res_bits, norm_dim,
          row_start, output_rows);
    });
  });
  return out;
}

at::Tensor vptq_linear_cuda(
    const at::Tensor& x, const at::Tensor& indices, const at::Tensor& centroids,
    const c10::optional<at::Tensor>& res_centroids,
    const c10::optional<at::Tensor>& outlier_indices,
    const c10::optional<at::Tensor>& outlier_centroids,
    const c10::optional<at::Tensor>& inverse_perm,
    const c10::optional<at::Tensor>& weight_scale,
    const c10::optional<at::Tensor>& weight_bias,
    const c10::optional<at::Tensor>& bias, int64_t group_size,
    int64_t in_features, int64_t out_features, int64_t vector_len,
    int64_t outlier_size, int64_t outlier_vector_len, int64_t num_centroids,
    int64_t num_res_centroids, int64_t index_bits, int64_t res_bits,
    int64_t norm_dim, bool validate_on_device) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "VPTQ CUDA expects contiguous CUDA activations");
  TORCH_CHECK(x.dim() >= 1, "VPTQ CUDA activations must have at least one dimension");
  TORCH_CHECK(in_features > 0 && out_features > 0, "VPTQ CUDA feature sizes must be positive");
  TORCH_CHECK(x.size(-1) == in_features, "VPTQ CUDA activation width mismatch");
  TORCH_CHECK(x.scalar_type() == centroids.scalar_type(), "VPTQ CUDA activation/codebook dtypes must match");
  TORCH_CHECK(indices.is_cuda() && indices.device() == x.device(),
              "VPTQ CUDA indices must be on the activation device");
  c10::cuda::CUDAGuard guard(x.device());
  validate_vptq_inputs(
      indices, centroids, res_centroids, outlier_indices, outlier_centroids,
      inverse_perm, weight_scale, weight_bias, group_size, in_features,
      out_features, vector_len, outlier_size, outlier_vector_len, num_centroids,
      num_res_centroids, index_bits, res_bits, norm_dim, validate_on_device);
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->device() == x.device() && bias->is_contiguous(),
                "VPTQ CUDA bias must be contiguous and on the activation device");
    TORCH_CHECK(bias->scalar_type() == x.scalar_type() || bias->scalar_type() == at::kFloat,
                "VPTQ CUDA bias has an unexpected dtype");
    TORCH_CHECK(bias->numel() == out_features, "VPTQ CUDA bias width mismatch");
  }
  const int64_t batch = x.numel() / in_features;
  auto output = at::empty({batch, out_features}, x.options());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "vptq_linear", [&] {
    if (batch == 0) return;
    // Specialize the output epilogue only. The optional weight_bias belongs
    // to codebook normalization and remains independent of the output bias.
    auto launch = [&](auto with_bias) {
      launch_linear<scalar_t, scalar_t, decltype(with_bias)::value>(
          x, output, indices, centroids, res_centroids, outlier_indices,
          outlier_centroids, inverse_perm, weight_scale, weight_bias,
          bias, batch, group_size, in_features, out_features, vector_len, outlier_size,
          outlier_vector_len, num_centroids, num_res_centroids, index_bits, res_bits, norm_dim);
    };
    // NVCC instantiates both kernel variants for a discarded branch in
    // this non-template dispatch lambda. Keep the extra launch out of
    // the default translation unit so its device code is never emitted.
#if defined(GPTQMODEL_VPTQ_SPECIALIZE_BIAS)
    if (!bias.has_value()) return launch(std::false_type{});
#endif
    launch(std::true_type{});
  });
  auto shape = x.sizes().vec();
  shape.back() = out_features;
  return output.view(shape);
}

}  // namespace gptqmodel::vptq
