// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Grouped EXL3 routed-expert kernels, K = 2 instances.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
#include "../exl3_moe_grouped_decode.cuh"
#include "../exl3_moe_grouped_prefill.cuh"
#include "../exl3_moe_grouped.cuh"

template <int CB, bool EXACT>
static void* decode_kernel_cb(int stg)
{
    return stg == 2 ? reinterpret_cast<void*>(exl3g::cutlass_decode_kernel<2, CB, EXACT, 2>)
                    : reinterpret_cast<void*>(exl3g::cutlass_decode_kernel<2, CB, EXACT, 0>);
}

void* exl3_grouped_decode_kernel_k2(int cb, bool exact, int stg)
{
    switch (cb)
    {
        case 0: return exact ? decode_kernel_cb<0, true>(stg) : decode_kernel_cb<0, false>(stg);
        case 1: return exact ? decode_kernel_cb<1, true>(stg) : decode_kernel_cb<1, false>(stg);
        case 2: return exact ? decode_kernel_cb<2, true>(stg) : decode_kernel_cb<2, false>(stg);
    }
    return nullptr;
}

template <int CB>
static void* prefill_kernel_cb(int which, int& smem)
{
    if (which == 1) { smem = exl3p::w13_smem_bytes<2>(); return reinterpret_cast<void*>(exl3p::cutlass_w13_kernel<2, CB>); }
    smem = exl3p::w2_smem(2);
    return reinterpret_cast<void*>(exl3p::cutlass_w2_kernel<2, CB>);
}

void* exl3_grouped_prefill_kernel_k2(int cb, int which, int& smem)
{
    if (which == 0) { smem = 0; return reinterpret_cast<void*>(exl3p::cutlass_rotate_kernel); }
    switch (cb)
    {
        case 0: return prefill_kernel_cb<0>(which, smem);
        case 1: return prefill_kernel_cb<1>(which, smem);
        case 2: return prefill_kernel_cb<2>(which, smem);
    }
    return nullptr;
}

void* exl3_grouped_combine_kernel() { return reinterpret_cast<void*>(exl3p::cutlass_combine_kernel); }
#endif
