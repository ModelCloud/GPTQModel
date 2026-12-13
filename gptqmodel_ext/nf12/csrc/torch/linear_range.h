// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nf12/nf12.h>

namespace nf12::torch_detail {

cudaError_t repair_biased_linear_range(const nf12_weight_t& weight, const void* x,
                                      int64_t rows, int64_t ldx, const void* bias, void* output,
                                      cudaStream_t stream);

}  // namespace nf12::torch_detail
