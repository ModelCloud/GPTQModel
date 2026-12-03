// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <torch/library.h>

namespace cptc_cpu {
at::Tensor encode(const at::Tensor& blocks, const at::Tensor& decoded, int64_t bits, int64_t isa);
int64_t isa();
}  // namespace cptc_cpu

TORCH_LIBRARY(gptqmodel_cptc_cpu, m) {
  m.def("encode(Tensor blocks, Tensor decoded_states, int bits, int isa=-1) -> Tensor");
  m.def("isa() -> int", &cptc_cpu::isa);
}

TORCH_LIBRARY_IMPL(gptqmodel_cptc_cpu, CPU, m) { m.impl("encode", cptc_cpu::encode); }
