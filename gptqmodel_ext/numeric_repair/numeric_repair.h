// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <torch/extension.h>

#include <optional>

namespace gptqmodel::numeric_repair {

at::Tensor cast_repair_linear_output(
    const at::Tensor& src,
    const at::Tensor& x,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias);

}  // namespace gptqmodel::numeric_repair
