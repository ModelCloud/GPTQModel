// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include "twla_feedback.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace twla_feedback {

namespace {

constexpr int64_t kMaxBlockColumns = 1024;

__global__ void column_feedback_kernel(
    float* work,
    const float* recon,
    const float* hinv,
    int64_t start,
    int64_t end,
    int64_t columns,
    int64_t work_row_stride,
    int64_t recon_row_stride,
    int64_t hinv_row_stride,
    int64_t hinv_col_stride) {
  const int64_t row = blockIdx.x;
  const int64_t count = end - start;
  const int lane = threadIdx.x;
  __shared__ float errors[kMaxBlockColumns];
  __shared__ unsigned char valid[kMaxBlockColumns];

  const int64_t work_base = row * work_row_stride;
  const int64_t recon_base = row * recon_row_stride;

  float value = 0.0f;
  if (lane < count) {
    const float diagonal =
        hinv[(start + lane) * hinv_row_stride + (start + lane) * hinv_col_stride];
    valid[lane] = isfinite(diagonal) && diagonal != 0.0f;
    value = work[work_base + start + lane];
  }
  __syncthreads();

  for (int64_t pivot = 0; pivot < count; ++pivot) {
    if (lane == pivot) {
      if (valid[pivot]) {
        const float diagonal =
            hinv[(start + pivot) * hinv_row_stride + (start + pivot) * hinv_col_stride];
        errors[pivot] = __fdiv_rn(
            __fsub_rn(value, recon[recon_base + pivot]), diagonal);
      } else {
        errors[pivot] = 0.0f;
      }
    }
    __syncthreads();
    if (lane < count && lane > pivot && valid[pivot]) {
      const float factor =
          hinv[(start + pivot) * hinv_row_stride + (start + lane) * hinv_col_stride];
      value = __fsub_rn(value, __fmul_rn(errors[pivot], factor));
    }
  }

  for (int64_t tail = end + lane; tail < columns; tail += blockDim.x) {
    float current = work[work_base + tail];
    for (int64_t column = 0; column < count; ++column) {
      if (!valid[column]) {
        continue;
      }
      const float factor =
          hinv[(start + column) * hinv_row_stride + tail * hinv_col_stride];
      current = __fsub_rn(current, __fmul_rn(errors[column], factor));
    }
    work[work_base + tail] = current;
  }
}

}  // namespace

void column_feedback_cuda(
    at::Tensor work,
    const at::Tensor& recon,
    const at::Tensor& hinv,
    int64_t start,
    int64_t end) {
  TORCH_CHECK(work.dim() == 2 && recon.dim() == 2 && hinv.dim() == 2,
              "TWLA feedback expects 2D work, reconstruction and factor tensors");
  TORCH_CHECK(work.scalar_type() == at::kFloat && recon.scalar_type() == at::kFloat
              && hinv.scalar_type() == at::kFloat,
              "TWLA feedback expects float32 tensors");
  TORCH_CHECK(work.device() == recon.device() && work.device() == hinv.device(),
              "TWLA feedback tensors must share one device");
  TORCH_CHECK(work.device().is_cuda(), "TWLA CUDA feedback requires CUDA tensors");
  TORCH_CHECK(work.stride(1) == 1 && recon.stride(1) == 1,
              "TWLA feedback expects contiguous columns");
  const int64_t rows = work.size(0);
  const int64_t columns = work.size(1);
  const int64_t count = end - start;
  TORCH_CHECK(recon.size(0) == rows && recon.size(1) == count
              && hinv.size(0) == columns && hinv.size(1) == columns,
              "TWLA feedback operand shapes do not match");
  TORCH_CHECK(start >= 0 && end > start && end <= columns,
              "TWLA feedback block is outside the weight width");
  TORCH_CHECK(count <= kMaxBlockColumns,
              "TWLA CUDA feedback supports blocks up to 1024 columns");
  if (rows == 0) {
    return;
  }

  const c10::cuda::CUDAGuard device_guard(work.device());
  auto stream = at::cuda::getCurrentCUDAStream(work.device().index());
  const int64_t threads = std::min<int64_t>(
      kMaxBlockColumns, std::max<int64_t>(32, ((count + 31) / 32) * 32));
  column_feedback_kernel<<<static_cast<unsigned int>(rows), static_cast<unsigned int>(threads), 0, stream>>>(
      work.data_ptr<float>(),
      recon.const_data_ptr<float>(),
      hinv.const_data_ptr<float>(),
      start,
      end,
      columns,
      work.stride(0),
      recon.stride(0),
      hinv.stride(0),
      hinv.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace twla_feedback

TORCH_LIBRARY_IMPL(gptqmodel_twla_feedback, CUDA, m) {
  m.impl("column_feedback", twla_feedback::column_feedback_cuda);
}
