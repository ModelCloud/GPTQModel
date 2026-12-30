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

__device__ double wide_dot(
    const Input* x, const unsigned char* weight, const unsigned char* scales,
    const float* global, const void* bias, Index row, Index col, Index k,
    Index scale_stride, Index bias_stride) {
    double dot = 0.;
#if MXFP8
    for (Index base = 0; base < k; base += 32) {
        unsigned raw = scales[col * scale_stride + base / 32];
        if (raw == 255) return __uint_as_float(0x7fc00000);
        // E8M0 scales include 2^-127. Construct the power of two in FP64.
        double scale = __longlong_as_double((Index(raw) + 896) << 52);
        #pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            double w = e4m3(weight[col * k + base + i]) * scale;
            dot += double(expand(x[row * k + base + i])) * w;
        }
    }
    double y = dot;
#else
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
#endif
#if BIAS == 1
    y += ((const float*)bias)[col * bias_stride];
#elif BIAS == 2
    y += ((const double*)bias)[col * bias_stride];
#endif
    return y;
}

__device__ void store_wide(Output* out, Index index, double y) {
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

#if !GEMM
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
    double y = wide_dot(x, weight, scales, global, bias, row, col, k, scale_stride, bias_stride);
    store_wide(out, index, y);
}

#else
#if MXFP8
__device__ unsigned decode_mx_pair(unsigned short pair, float scale) {
    unsigned w;
    float lo, hi;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(w) : "h"(pair));
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"((unsigned short)w));
    asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"((unsigned short)(w >> 16)));
#if INPUT == 1
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(hi * scale), "f"(lo * scale));
#else
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(hi * scale), "f"(lo * scale));
#endif
    return w;
}

#else
// The E2M1 magnitudes are exact high bytes of halfs. PRMT looks up both
// nibbles, then inserts a zero low byte for each half.
__device__ unsigned decode_pair(unsigned pair, unsigned scale) {
    unsigned hi = __byte_perm(0x3e3c3800, 0x46444240, pair)
                  | ((pair & 8) << 4) | ((pair & 128) << 8);
    unsigned w = __byte_perm(hi, 0, 0x1404);
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(w) : "r"(w), "r"(scale));
#if INPUT == 2
    // All finite E2M1 * E4M3 products fit exactly in both formats.
    float lo, upper;
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"((unsigned short)w));
    asm("cvt.f32.f16 %0, %1;" : "=f"(upper) : "h"((unsigned short)(w >> 16)));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(upper), "f"(lo));
#endif
    return w;
}

#endif

#if MXFP8
extern "C" __global__ void cutlass_mxfp8_mma(
#else
extern "C" __global__ void cutlass_nvfp4_mma(
#endif
    const Input* x, const unsigned char* weight, const unsigned char* scales,
    const float* global, const float* bias, Output* out,
    Index n, Index k, Index scale_stride, Index rows) {
    int lane = threadIdx.x % 32;
    Index m = blockIdx.x * 16LL;
    Index col = (Index(blockIdx.z) * gridDim.y + blockIdx.y) * 16;
    if (col >= n) return;
    float acc[2][4] = {};
    #pragma unroll 4
    for (Index base = 0; base < k; base += 16) {
        unsigned a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            Index row = m + lane / 4 + i % 2 * 8;
            a[i] = ((const unsigned*)x)[((row < rows ? row : m) * k + base) / 2 + lane % 4 + i / 2 * 4];
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            Index c = col + j * 8 + lane / 4;
            if (c >= n) c = col;
#if MXFP8
            unsigned raw = scales[c * scale_stride + base / 32];
            // Outside these ranges E4M3 * E8M0 may round or overflow in
            // the MMA operand. A NaN sentinel requests FP64 for that column.
            bool exact = INPUT == 1 ? (raw >= 112 && raw <= 134) : (raw >= 3 && raw <= 246);
            float scale = __uint_as_float(exact ? raw << 23 : 0x7fc00000u);
            auto p = (const unsigned short*)(weight + c * k + base) + lane % 4;
            unsigned b0 = decode_mx_pair(p[0], scale), b1 = decode_mx_pair(p[4], scale);
#else
            unsigned raw = scales[c * scale_stride + base / 16];
            unsigned scale;
            unsigned short dup = (CLAMP && !raw ? 1u : raw) * 257;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(scale) : "h"(dup));
            auto p = weight + (c * k + base) / 2 + lane % 4;
            unsigned b0 = decode_pair(p[0], scale), b1 = decode_pair(p[4], scale);
#endif
#if INPUT == 1
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
#else
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
#endif
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        }
    }
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 4; ++i) {
            Index row = m + lane / 4 + i / 2 * 8;
            Index c = col + j * 8 + lane % 4 * 2 + i % 2;
            if (row >= rows || c >= n) continue;
            float v = acc[j][i];
#if !MXFP8
            v *= *global;
#endif
#if BIAS
            v += bias[c];
#endif
            if (!isfinite(v)) {
                double y = wide_dot(x, weight, scales, global, bias, row, c, k, scale_stride, 1);
#if MXFP8
                store_wide(out, row * n + c, y);
                continue;
#else
                v = float(y);
#endif
            }
#if INPUT == 1
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out[row * n + c]) : "f"(v));
#else
            asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out[row * n + c]) : "f"(v));
#endif
        }
    }
}
#endif
