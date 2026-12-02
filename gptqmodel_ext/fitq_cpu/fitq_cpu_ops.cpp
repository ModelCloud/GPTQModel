// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <torch/library.h>

#include <tuple>

namespace fitq_cpu {
std::tuple<at::Tensor, at::Tensor> encode(const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                          int64_t, int64_t, int64_t, int64_t);
int64_t isa();
}  // namespace fitq_cpu

// `encode` takes the arguments of torch.ops.gptqmodel_fitq.encode (the GPU
// encoder) plus an optional ISA cap: -1 = best available, 0 = scalar,
// 1 = AVX2, 2 = AVX-512. `isa()` reports the path `encode` uses by default.
TORCH_LIBRARY(gptqmodel_fitq_cpu, m) {
  m.def("encode(Tensor targets, int L, int kS, int family, int sc, int delta, int f_bits, int keep, "
        "int per_parent, int warmup, int isa=-1) -> (Tensor, Tensor)");
  m.def("isa() -> int", &fitq_cpu::isa);
}

TORCH_LIBRARY_IMPL(gptqmodel_fitq_cpu, CPU, m) { m.impl("encode", fitq_cpu::encode); }
