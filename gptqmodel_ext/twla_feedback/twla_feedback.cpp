// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include "twla_feedback.h"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace twla_feedback {

void check_tensors(
    const at::Tensor& work,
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
  TORCH_CHECK(work.stride(1) == 1 && recon.stride(1) == 1,
              "TWLA feedback expects contiguous columns");
  const int64_t rows = work.size(0);
  const int64_t columns = work.size(1);
  TORCH_CHECK(rows <= 1 || work.stride(0) >= columns,
              "TWLA feedback cannot update overlapping work rows");
  TORCH_CHECK(!work.is_alias_of(recon) && !work.is_alias_of(hinv),
              "TWLA feedback requires separate work storage");
  TORCH_CHECK(recon.size(0) == rows && hinv.size(0) == columns
              && hinv.size(1) == columns,
              "TWLA feedback operand shapes do not match");
  TORCH_CHECK(start >= 0 && end > start && end <= columns,
              "TWLA feedback block is outside the weight width");
  TORCH_CHECK(recon.size(1) == end - start,
              "TWLA feedback reconstruction width does not match the block");
}

void column_feedback_cpu(
    at::Tensor work,
    const at::Tensor& recon,
    const at::Tensor& hinv,
    int64_t start,
    int64_t end) {
  check_tensors(work, recon, hinv, start, end);
  TORCH_CHECK(work.device().is_cpu(), "TWLA CPU feedback requires a CPU tensor");

  const int64_t rows = work.size(0);
  const int64_t columns = work.size(1);
  const int64_t count = end - start;
  if (rows == 0 || count == 0) {
    return;
  }

  float* work_ptr = work.data_ptr<float>();
  const float* recon_ptr = recon.const_data_ptr<float>();
  const float* hinv_ptr = hinv.const_data_ptr<float>();
  const int64_t work_row_stride = work.stride(0);
  const int64_t recon_row_stride = recon.stride(0);
  const int64_t hinv_row_stride = hinv.stride(0);
  const int64_t hinv_col_stride = hinv.stride(1);

  std::vector<float> diagonal(count);
  std::vector<unsigned char> valid(count);
  for (int64_t column = 0; column < count; ++column) {
    const int64_t row = start + column;
    const float value = hinv_ptr[row * hinv_row_stride + row * hinv_col_stride];
    diagonal[column] = value;
    valid[column] = std::isfinite(value) && value != 0.0f;
  }

  const int64_t threads = std::max(1, at::get_num_threads());
  const int64_t grain = std::max<int64_t>(1, rows / (threads * 2));
  at::parallel_for(0, rows, grain, [&](int64_t row_begin, int64_t row_end) {
    std::vector<float> values(count);
    std::vector<float> errors(count);
    for (int64_t row = row_begin; row < row_end; ++row) {
      const int64_t work_base = row * work_row_stride;
      const int64_t recon_base = row * recon_row_stride;
      for (int64_t column = 0; column < count; ++column) {
        values[column] = work_ptr[work_base + start + column];
      }
      for (int64_t column = 0; column < count; ++column) {
        if (!valid[column]) {
          errors[column] = 0.0f;
          continue;
        }
        const float error =
            (values[column] - recon_ptr[recon_base + column]) / diagonal[column];
        errors[column] = error;
        const int64_t hinv_base =
            (start + column) * hinv_row_stride + start * hinv_col_stride;
        for (int64_t next = column + 1; next < count; ++next) {
          const float factor = hinv_ptr[hinv_base + next * hinv_col_stride];
          values[next] = values[next] - error * factor;
        }
      }
      for (int64_t tail = end; tail < columns; ++tail) {
        float value = work_ptr[work_base + tail];
        for (int64_t column = 0; column < count; ++column) {
          if (!valid[column]) {
            continue;
          }
          const float factor = hinv_ptr[
              (start + column) * hinv_row_stride + tail * hinv_col_stride];
          value = value - errors[column] * factor;
        }
        work_ptr[work_base + tail] = value;
      }
    }
  });
}

}  // namespace twla_feedback

TORCH_LIBRARY(gptqmodel_twla_feedback, m) {
  m.def("column_feedback(Tensor(a!) work, Tensor recon, Tensor hinv, int start, int end) -> ()");
}

TORCH_LIBRARY_IMPL(gptqmodel_twla_feedback, CPU, m) {
  m.impl("column_feedback", twla_feedback::column_feedback_cpu);
}
