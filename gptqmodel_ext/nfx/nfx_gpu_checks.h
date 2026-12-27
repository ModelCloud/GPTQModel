// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/extension.h>
#include <limits>
#include <optional>
#include "nfx_format.h"

namespace {
void check_weight(const torch::Tensor& packed, const torch::Tensor& escapes,
                  int64_t base, int64_t n, int64_t k, int width, int alignment) {
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == torch::kUInt8 &&
              packed.is_contiguous() && packed.dim() == 2, "packed must be a contiguous GPU uint8 matrix");
  TORCH_CHECK(n >= 0 && k >= 0 && k % NFX_GROUP == 0 && packed.size(0) == n &&
              packed.size(1) % width == 0 && packed.size(1) / width == k / NFX_GROUP,
              "packed shape does not match N and K");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(packed.data_ptr()) % alignment == 0, "packed is misaligned");
  const bool nf28 = width == NF28_GROUP_BYTES;
  TORCH_CHECK(base >= 0 && base <= (nf28 ? NF28_MAX_EXP_BASE : NF57_MAX_EXP_BASE), "invalid exp_base");
  TORCH_CHECK(escapes.device() == packed.device() && escapes.is_contiguous() &&
              escapes.dim() == 2 && escapes.size(1) == NFX_GROUP &&
              escapes.scalar_type() == (nf28 ? torch::kInt32 : torch::kInt64),
              "escapes must be a contiguous [E, 8] integer table on the packed device");
}

void check_linear(const torch::Tensor& x, const torch::Tensor& packed,
                  const std::optional<torch::Tensor>& bias, torch::ScalarType dtype) {
  TORCH_CHECK(x.is_cuda() && x.device() == packed.device() && x.is_contiguous() &&
              x.scalar_type() == dtype && x.dim() == 2, "invalid x dtype, shape, strides or device");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x is misaligned");
  TORCH_CHECK(packed.dim() == 2, "packed must be a matrix");
  if (bias) {
    TORCH_CHECK(bias->device() == x.device() && bias->is_contiguous() &&
                bias->scalar_type() == dtype && bias->dim() == 1 && bias->size(0) == packed.size(0),
                "invalid bias dtype, shape, strides or device");
  }
}

int checked_blocks(int64_t blocks) {
  TORCH_CHECK(blocks > 0 && blocks <= std::numeric_limits<int>::max(), "grid exceeds launch limits");
  return static_cast<int>(blocks);
}
}  // namespace
