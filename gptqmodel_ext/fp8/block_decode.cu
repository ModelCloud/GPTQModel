// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Contract: docs/fp8-block-scale-decode.md
using Index = long long;
#if OUTPUT == 0
using Scalar = float;
#else
using Scalar = unsigned short;
#endif

__device__ Scalar narrow(float value) {
#if OUTPUT == 0
    return value;
#else
    unsigned short bits;
#if OUTPUT == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#endif
    return bits;
#endif
}

__device__ unsigned decode_pair(unsigned short codes) {
#if E4M3
    unsigned halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(codes));
    return halves;
#else
    // E5M2 is the high byte of an IEEE half, including subnormals.
    return ((codes & 255u) << 8) | ((codes & 0xff00u) << 16);
#endif
}

extern "C" __global__ void cutlass_fp8_block_decode(
    const unsigned char* codes, const float* scales, Scalar* out,
    int cols, Index wr, Index wc, Index sr, Index sc) {
    Index row = blockIdx.x;
    Index col = ((Index(blockIdx.z) * gridDim.y + blockIdx.y) * blockDim.x + threadIdx.x) * VEC;
    if (col >= cols) return;

    float scale = scales[(row / HEIGHT) * sr + (col / WIDTH) * sc];
#if FP8_NEGATE_SCALE
    scale = -scale;
#endif
    const unsigned char* src = codes + row * wr + col * wc;
    struct __align__(VEC * sizeof(Scalar)) Pack { Scalar v[VEC]; };
    Pack result;
    #pragma unroll
    for (int i = 0; i < VEC; i += 2) {
#if VEC == 1
        unsigned bits = decode_pair(*src);
#else
        unsigned bits = decode_pair(*(const unsigned short*)(src + i));
#endif
        #pragma unroll
        for (int j = 0; j < (VEC == 1 ? 1 : 2); ++j) {
            unsigned short half = bits >> (16 * j);
            float code;
            asm("cvt.f32.f16 %0, %1;" : "=f"(code) : "h"(half));
            result.v[i + j] = narrow(INVERSE ? __fdiv_rn(code, scale) : code * scale);
        }
    }
    *(Pack*)(out + row * cols + col) = result;
}
