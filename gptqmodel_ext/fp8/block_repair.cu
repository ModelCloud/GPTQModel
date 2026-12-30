// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Contract: docs/fp8-block-scale-decode.md
using BF = unsigned short;
using Index = long long;

__device__ float expand(BF raw) {
    return __uint_as_float(unsigned(raw) << 16);
}

struct __align__(16) Packed { BF bits[8]; };

// Reuse the GEMM's decoded BF16 weight. Each finite element needs only a scan.
extern "C" __global__ void cutlass_fp8_block_repair(
    const BF* x, const BF* decoded, BF* out, const void* bias,
    Index m, Index n, Index k, Index xr, Index xc, Index yr, Index yc) {
    Index base = (Index(blockIdx.x) * blockDim.x + threadIdx.x) * VEC;
    Index row = Index(blockIdx.z) * gridDim.y + blockIdx.y;
    if (row >= m || base >= n) return;
    BF* dst = out + row * yr + base * yc;
#if VEC == 8
    Packed pack = *(const Packed*)dst;
    unsigned pending = 0;
    #pragma unroll
    for (int i = 0; i < VEC; ++i) {
        if ((pack.bits[i] & 0x7f80u) == 0x7f80u) pending |= 1u << i;
    }
    if (!pending) return;
#endif
    #pragma unroll 1
    for (int i = 0; i < VEC; ++i) {
#if VEC == 8
        if (!(pending & (1u << i))) continue;
#else
        if ((*dst & 0x7f80u) != 0x7f80u) continue;
#endif
        Index col = base + i;
        BF& value = dst[i];
        double acc = 0;
        #pragma unroll 4
        for (Index j = 0; j < k; ++j) {
            acc += double(expand(x[row * xr + j * xc])) * double(expand(decoded[col * k + j]));
        }
#if DOUBLE_BIAS
        if (bias) acc += ((const double*)bias)[col];
#else
        if (bias) acc += ((const float*)bias)[col];
#endif
        // Round to odd at FP32 to avoid a second nearest-even rounding.
        float t = __double2float_rz(acc);
        if (double(t) != acc) t = __uint_as_float(__float_as_uint(t) | 1u);
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(value) : "f"(t));
    }
}
