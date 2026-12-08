// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <torch/library.h>

#include <tuple>

namespace fitq_cpu {
std::tuple<at::Tensor, at::Tensor> encode(const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                          int64_t, int64_t, int64_t, int64_t);
int64_t isa();
at::Tensor dequant_rows(const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                        double, double, int64_t, int64_t, int64_t, int64_t);
}  // namespace fitq_cpu

// `encode` takes the arguments of torch.ops.gptqmodel_fitq.encode (the GPU
// encoder) plus an optional ISA cap: -1 = best available, 0 = scalar,
// 1 = AVX2, 2 = AVX-512. `isa()` reports the path `encode` uses by default.
// `dequant_rows` decodes a bounded tile-row range of a packed FITQ record to
// fp32; it is the CPU counterpart of torch.ops.gptqmodel_fitq.dequant.
TORCH_LIBRARY(gptqmodel_fitq_cpu, m) {
  m.def("encode(Tensor targets, int L, int kS, int family, int sc, int delta, int f_bits, int keep, "
        "int per_parent, int warmup, int isa=-1) -> (Tensor, Tensor)");
  m.def("isa() -> int", &fitq_cpu::isa);
  m.def("dequant_rows(Tensor streams, Tensor s_row, int L, int kS, int family, int sc, int delta, int f_bits, "
        "float centre, float unit, int rows, int cols, int row_start, int row_end) -> Tensor");
}

TORCH_LIBRARY_IMPL(gptqmodel_fitq_cpu, CPU, m) {
  m.impl("encode", fitq_cpu::encode);
  m.impl("dequant_rows", fitq_cpu::dequant_rows);
}
