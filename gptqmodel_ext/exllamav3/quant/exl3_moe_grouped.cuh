// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Grouped EXL3 routed-expert kernels (decode stream-K GEMV and prefill grouped tensor-core GEMM)
// over GPTQModel's per-expert EXL3 projections. Kernels: exl3_moe_grouped_decode.cuh,
// exl3_moe_grouped_prefill.cuh; instantiated per K in comp_units/exl3_moe_grouped_k{2,3}.cu.
#pragma once

#include <ATen/Tensor.h>
#include <cstdint>

// Kernel entry points of one bit width. stg 0 = gate/up, 2 = down; which: 0 rotate, 1 gate/up, 2 down.
void* exl3_grouped_decode_kernel_k2(int cb, bool exact, int stg);
void* exl3_grouped_decode_kernel_k3(int cb, bool exact, int stg);
void* exl3_grouped_prefill_kernel_k2(int cb, int which, int& smem);
void* exl3_grouped_prefill_kernel_k3(int cb, int which, int& smem);
void* exl3_grouped_combine_kernel();

// Routed-expert stage: out[t] = sum_j bf16(down_e(h)) with h = bf16(silu(gate_e(x)) * up_e(x) * wt).
// mode 0 = auto (decode for <= 64 pairs, else prefill), 1 = decode, 2 = prefill.
void exl3_moe_grouped
(
    const at::Tensor& x,            // [T, H] fp16, divided by xscale
    const at::Tensor& xscale,       // [T] fp32
    const at::Tensor& eid,          // [T * topk] int32, per token sorted ascending
    const at::Tensor& wt,           // [T * topk] fp32
    int64_t topk,
    int64_t intermediate,           // I (gate/up out, down in)
    const at::Tensor& g_tr, const at::Tensor& g_su, const at::Tensor& g_sv,
    const at::Tensor& u_tr, const at::Tensor& u_su, const at::Tensor& u_sv,
    const at::Tensor& d_tr, const at::Tensor& d_su, const at::Tensor& d_sv,
    int64_t K, int64_t cb, bool exact,
    double limit, double ps13, double ps2,
    at::Tensor& workspace,          // int32, zero before the first launch, self-resetting
    at::Tensor& out,                // [T, H] fp32
    int64_t mode
);

// Operator probe for tests: gu = x[t] @ [W_gate | W_up] (fp32 [pairs, 2I], unrounded) and
// y = h @ W_down (fp32 [pairs, H], unrounded) for every pair, through the same decode (mode 1) or
// prefill (mode 2) kernels.
void exl3_moe_grouped_probe
(
    const at::Tensor& x, const at::Tensor& xscale, const at::Tensor& eid, const at::Tensor& h,
    int64_t topk, int64_t intermediate,
    const at::Tensor& g_tr, const at::Tensor& g_su, const at::Tensor& g_sv,
    const at::Tensor& u_tr, const at::Tensor& u_su, const at::Tensor& u_sv,
    const at::Tensor& d_tr, const at::Tensor& d_su, const at::Tensor& d_sv,
    int64_t K, int64_t cb, bool exact, double ps13, double ps2,
    at::Tensor& workspace, at::Tensor& gu, at::Tensor& y, int64_t mode
);

int64_t exl3_moe_grouped_workspace_len(int64_t H, int64_t I);
