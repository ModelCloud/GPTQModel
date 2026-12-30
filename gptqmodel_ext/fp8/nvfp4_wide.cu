// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Contract: docs/nvfp4.md
using Index = long long;
#if INPUT == 0
using Input = float;
#else
using Input = unsigned short;
#endif
#if REPAIR
using Output = float;
#else
using Output = Input;
#endif

__device__ float expand(Input raw) {
#if INPUT == 0
    return raw;
#elif INPUT == 1
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(raw));
    return x;
#else
    return __uint_as_float(unsigned(raw) << 16);
#endif
}

__device__ float e2m1(unsigned code) {
    // E2M1 normals have exponent bias one, subnormals have a 0.5 step.
    unsigned mag = code & 7u;
    float value = mag < 2 ? mag * .5f : __uint_as_float((mag + 252u) << 22);
    return code & 8u ? -value : value;
}

__device__ float e4m3(unsigned code) {
    unsigned mag = code & 127u;
    float value = mag < 8 ? mag * 0x1p-9f : __uint_as_float((mag + 960u) << 20);
    if (mag == 127u) value = __uint_as_float(0x7fc00000);
    return code & 128u ? -value : value;
}

extern "C" __global__ void cutlass_nvfp4_wide(
    const Input* x, const unsigned char* weight, const unsigned char* scales,
    const float* global, const void* bias, Output* out,
    Index n, Index k, Index scale_stride, Index bias_stride) {
    Index row = blockIdx.x;
    Index col = (Index(blockIdx.z) * gridDim.y + blockIdx.y) * blockDim.x + threadIdx.x;
    if (col >= n) return;
    Index index = row * n + col;
#if REPAIR
    if (isfinite(out[index])) return;
#endif
    double dot = 0.;
    for (Index base = 0; base < k; base += 16) {
        unsigned raw = scales[col * scale_stride + base / 16];
        float scale = e4m3(CLAMP && !raw ? 1u : raw);
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            unsigned pair = weight[(col * k + base + i) / 2];
            dot += double(expand(x[row * k + base + i])) * (e2m1(pair & 15) * scale);
            dot += double(expand(x[row * k + base + i + 1])) * (e2m1(pair >> 4) * scale);
        }
    }
    double y = __dmul_rn(dot, double(*global));
#if BIAS == 1
    y += ((const float*)bias)[col * bias_stride];
#elif BIAS == 2
    y += ((const double*)bias)[col * bias_stride];
#endif
#if REPAIR || INPUT == 0
    out[index] = float(y);
#elif INPUT == 1
    asm("cvt.rn.f16.f64 %0, %1;" : "=h"(out[index]) : "d"(y));
#else
    // Round to odd before the FP32 -> BF16 conversion to avoid double rounding.
    float t = __double2float_rz(y);
    if (double(t) != y) t = __uint_as_float(__float_as_uint(t) | 1u);
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out[index]) : "f"(t));
#endif
}
