// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>

namespace twla_feedback {

void check_tensors(
    const at::Tensor& work,
    const at::Tensor& recon,
    const at::Tensor& hinv,
    int64_t start,
    int64_t end);

void column_feedback_cpu(
    at::Tensor work,
    const at::Tensor& recon,
    const at::Tensor& hinv,
    int64_t start,
    int64_t end);

void column_feedback_cuda(
    at::Tensor work,
    const at::Tensor& recon,
    const at::Tensor& hinv,
    int64_t start,
    int64_t end);

}  // namespace twla_feedback
