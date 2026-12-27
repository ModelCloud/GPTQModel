// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <torch/library.h>

#include "quant/exl3_moe_grouped.cuh"

namespace {

void run_exl3_moe_grouped(
    const at::Tensor& x, const at::Tensor& xscale, const at::Tensor& eid, const at::Tensor& wt,
    int64_t topk, int64_t intermediate,
    const at::Tensor& g_tr, const at::Tensor& g_su, const at::Tensor& g_sv,
    const at::Tensor& u_tr, const at::Tensor& u_su, const at::Tensor& u_sv,
    const at::Tensor& d_tr, const at::Tensor& d_su, const at::Tensor& d_sv,
    int64_t K, int64_t codebook, bool exact, double limit, double ps13, double ps2,
    at::Tensor& workspace, at::Tensor& out, int64_t mode
) {
    exl3_moe_grouped(x, xscale, eid, wt, topk, intermediate, g_tr, g_su, g_sv, u_tr, u_su, u_sv,
                     d_tr, d_su, d_sv, K, codebook, exact, limit, ps13, ps2, workspace, out, mode);
}

void run_exl3_moe_grouped_probe(
    const at::Tensor& x, const at::Tensor& xscale, const at::Tensor& eid, const at::Tensor& h,
    int64_t topk, int64_t intermediate,
    const at::Tensor& g_tr, const at::Tensor& g_su, const at::Tensor& g_sv,
    const at::Tensor& u_tr, const at::Tensor& u_su, const at::Tensor& u_sv,
    const at::Tensor& d_tr, const at::Tensor& d_su, const at::Tensor& d_sv,
    int64_t K, int64_t codebook, bool exact, double ps13, double ps2,
    at::Tensor& workspace, at::Tensor& gu, at::Tensor& y, int64_t mode
) {
    exl3_moe_grouped_probe(x, xscale, eid, h, topk, intermediate, g_tr, g_su, g_sv, u_tr, u_su, u_sv,
                           d_tr, d_su, d_sv, K, codebook, exact, ps13, ps2, workspace, gu, y, mode);
}

int64_t run_exl3_moe_grouped_workspace_len(int64_t hidden, int64_t intermediate)
{
    return exl3_moe_grouped_workspace_len(hidden, intermediate);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(gptqmodel_exllamav3, m) {
    m.def(
        "exl3_moe_grouped(Tensor x, Tensor xscale, Tensor eid, Tensor wt, int topk, int intermediate, "
        "Tensor g_tr, Tensor g_su, Tensor g_sv, Tensor u_tr, Tensor u_su, Tensor u_sv, "
        "Tensor d_tr, Tensor d_su, Tensor d_sv, int K, int codebook, bool exact, "
        "float limit, float ps13, float ps2, Tensor(a!) workspace, Tensor(b!) out, int mode=0) -> ()"
    );
    m.def(
        "exl3_moe_grouped_probe(Tensor x, Tensor xscale, Tensor eid, Tensor h, int topk, int intermediate, "
        "Tensor g_tr, Tensor g_su, Tensor g_sv, Tensor u_tr, Tensor u_su, Tensor u_sv, "
        "Tensor d_tr, Tensor d_su, Tensor d_sv, int K, int codebook, bool exact, "
        "float ps13, float ps2, Tensor(a!) workspace, Tensor(b!) gu, Tensor(c!) y, int mode) -> ()"
    );
    m.def("exl3_moe_grouped_workspace_len(int hidden, int intermediate) -> int");
}

TORCH_LIBRARY_IMPL(gptqmodel_exllamav3, CUDA, m) {
    m.impl("exl3_moe_grouped", run_exl3_moe_grouped);
    m.impl("exl3_moe_grouped_probe", run_exl3_moe_grouped_probe);
}

TORCH_LIBRARY_IMPL(gptqmodel_exllamav3, CompositeExplicitAutograd, m) {
    m.impl("exl3_moe_grouped_workspace_len", run_exl3_moe_grouped_workspace_len);
}
