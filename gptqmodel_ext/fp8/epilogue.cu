// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;

__device__ float unpack(unsigned short bits) {
    return __uint_as_float(unsigned(bits) << 16);
}

extern "C" __global__ void cutlass_fp8_lean_epilogue(
    unsigned short* out, const float* product, const unsigned short* x,
    const unsigned short* codes, const float* scale, const float* bias,
    const float* restore, Index columns, int width, Index ps, Index pc,
    Index xs, Index xc, Index cs, Index cc, Index ss, Index bs, Index os, float minimum) {
    Index row = blockIdx.x;
    Index col = Index(blockIdx.y) * blockDim.x + threadIdx.x;
    if (col >= columns) return;
    float p = product[row * ps + col * pc];
    float s = scale[col * ss];
    float b = BIAS ? bias[col * bs] : 0.f;
    float r = restore[row];
    float value = INVERSE ? __fdiv_rn(p, s) : __fmul_rn(p, s);
    if (BIAS) value += b;
    bool recompute = !isfinite(p) || (r == 1.f && !isfinite(value));
    // Cancellation can expose the rounding error of the FP32 scale operation.
    if (r != 1.f || recompute || (BIAS && fabsf(value) < fabsf(b) * 0x1p-12f)) {
        double wide = double(p) * fabsf(r);
        if (recompute || r < 0.f) {
            double dot = 0.;
            float limit = fabsf(r) * minimum;
#if DECODE
            #pragma unroll 8
#endif
            for (int k = 0; k < width; ++k) {
                float a = unpack(x[row * xs + k * xc]);
                if (recompute || fabsf(a) < limit)
                    dot += double(a) * unpack(codes[col * cs + k * cc]);
            }
            wide = recompute ? dot : wide + dot;
        }
        wide = INVERSE ? wide / s : __dmul_rn(wide, double(s));
        if (BIAS) wide += b;
        value = float(wide);
    }
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
    out[row * os + col] = result;
}
