// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <torch/library.h>

#include <tuple>

std::tuple<at::Tensor, at::Tensor> fitq_encode(const at::Tensor&, int64_t, int64_t, int64_t, int64_t,
                                               int64_t, int64_t, int64_t, int64_t, int64_t);
std::tuple<at::Tensor, at::Tensor> fitq_rotate_in(const at::Tensor&, const at::Tensor&, int64_t, bool);
at::Tensor fitq_gemv(const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                     int64_t, int64_t, int64_t, double, int64_t);
at::Tensor fitq_dequant(const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                        int64_t, int64_t, int64_t, int64_t, double, double);
at::Tensor fitq_finish(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                       const c10::optional<at::Tensor>&, int64_t, bool, bool, double, double, at::ScalarType);

at::Tensor fitq_mma(const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                    int64_t, int64_t, int64_t, double, int64_t);
at::Tensor fitq_forward(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                        const at::Tensor&, const c10::optional<at::Tensor>&, int64_t, int64_t, int64_t, int64_t,
                        int64_t, int64_t, int64_t, int64_t, int64_t, double, double, double, int64_t, int64_t, bool,
                        bool, int64_t, int64_t, int64_t);

TORCH_LIBRARY(gptqmodel_fitq, m) {
  m.def("encode(Tensor targets, int L, int kS, int family, int sc, int delta, int f_bits, int keep, "
        "int per_parent, int warmup) -> (Tensor, Tensor)");
  m.def("rotate_in(Tensor x, Tensor signs, int chunk, bool rotate) -> (Tensor, Tensor)");
  m.def("gemv(Tensor xr, Tensor streams, int N, int family, int L, int kS, int W, int Wc, int f_bits, int sc, "
        "int delta, float centre_int, int splits) -> Tensor");
  m.def("dequant(Tensor streams, Tensor s_row, int N, int K, int family, int L, int kS, int W, int Wc, int f_bits, "
        "int sc, int delta, float centre, float unit) -> Tensor");
  m.def("finish(Tensor partial, Tensor sum_parts, Tensor s_row, Tensor signs, Tensor? bias, int chunk, bool rotate, "
        "bool raw, float centre_frac, float unit, ScalarType out_dtype) -> Tensor");
  m.def("mma(Tensor xr, Tensor streams, int N, int family, int L, int kS, int W, int Wc, int f_bits, int sc, "
        "int delta, float centre_int, int splits) -> Tensor");
  m.def("forward(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor sign_out, Tensor? bias, int N, "
        "int family, int L, int kS, int W, int Wc, int f_bits, int sc, int delta, float centre, float centre_int, "
        "float unit, int chunk_in, int chunk_out, bool rot_in, bool rot_out, int splits, int gemv_max, "
        "int mma_max) -> Tensor");
}

TORCH_LIBRARY_IMPL(gptqmodel_fitq, CUDA, m) {
  m.impl("encode", fitq_encode);
  m.impl("rotate_in", fitq_rotate_in);
  m.impl("gemv", fitq_gemv);
  m.impl("dequant", fitq_dequant);
  m.impl("finish", fitq_finish);
  m.impl("mma", fitq_mma);
  m.impl("forward", fitq_forward);
}
