// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <torch/library.h>

#include <optional>

#include "numeric_repair.h"

namespace {

at::Tensor cast_repair_linear_output_dispatch(
    const at::Tensor& src,
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias) {
  return gptqmodel::numeric_repair::cast_repair_linear_output(
      src, x, weight, bias);
}

at::Tensor cast_repair_linear_output_meta(
    const at::Tensor& src,
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias) {
  (void)weight;
  (void)bias;
  return at::empty_like(src, src.options().dtype(x.scalar_type()));
}

}  // namespace

TORCH_LIBRARY(gptqmodel_numeric_repair, m) {
  m.def(
      "cast_repair_linear_output("
      "Tensor src, Tensor x, Tensor weight, Tensor? bias"
      ") -> Tensor");
}

TORCH_LIBRARY_IMPL(gptqmodel_numeric_repair, CUDA, m) {
  m.impl("cast_repair_linear_output", cast_repair_linear_output_dispatch);
}

TORCH_LIBRARY_IMPL(gptqmodel_numeric_repair, Meta, m) {
  m.impl("cast_repair_linear_output", cast_repair_linear_output_meta);
}
