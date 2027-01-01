// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;
using Half = unsigned short;

template<int Type> __device__ float read(const void* data, Index i) {
    if (Type == 0) return ((const float*)data)[i];
    Half bits = ((const Half*)data)[i];
    if (Type == 2) return __uint_as_float(unsigned(bits) << 16);
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ void write(void* data, Index i, float value) {
#if OUTPUT == 0
    ((float*)data)[i] = value;
#else
    Half bits;
#if OUTPUT == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#endif
    ((Half*)data)[i] = bits;
#endif
}

#ifdef DECODE
// One warp reads one row of 128 E2M1 values and eight swizzled scales.
extern "C" __global__ void cutlass_nvfp4_decode(
    const unsigned char* packed, const unsigned char* scales, const float* global,
    void* out, int width, Index rows,
    Index packed_row_stride, Index packed_col_stride,
    Index scale_group_stride, Index scale_col_stride) {
    Index row = Index(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    Index group = blockIdx.y;
    int lane = threadIdx.x % 32;
    int block = lane / 4;
    Index scale_col = (row / 128) * 1024 + (block / 4) * 512
                      + (row % 32) * 16 + ((row % 128) / 32) * 4 + block % 4;
    Index off = group * scale_group_stride + scale_col * scale_col_stride;
    Half scale = scales[off];
#if __CUDA_ARCH__ >= 890
    unsigned halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(scale));
    float local;
    asm("cvt.f32.f16 %0, %1;" : "=f"(local) : "h"(Half(halves)));
#else
    // E4M3FN to FP32 without SM89 conversion instructions or a scale buffer.
    // Normal exponents need a bias adjustment of 127 - 7, subnormals step by 2^-9.
    unsigned mag = scale & 127u;
    float local = mag < 8 ? mag * 0x1p-9f : __uint_as_float((mag + ((127u - 7u) << 3)) << 20);
    if (mag == 127u) local = __uint_as_float(0x7fc00000u);
    if (scale & 128u) local = -local;
#endif
    Index base = row * width + group * 128;
#if OUTPUT == 0
    struct __align__(16) Pack { float data[4]; };
#else
    struct __align__(8) Pack { Half data[4]; };
#endif
    Pack result;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        Index col = group * 64 + lane * 2 + j;
        Half pair = packed[row * packed_row_stride + col * packed_col_stride];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            // Twice the E2M1 magnitudes fit in eight packed nibbles.
            unsigned code = pair >> (4 * k);
            float v = ((0xc8643210u >> (4 * (code & 7))) & 15) * (code & 8 ? -.5f : .5f);
            write(result.data, j * 2 + k, v * local * *global);
        }
    }
    ((Pack*)out)[base / 4 + lane] = result;
}
#else
extern "C" __global__ void cutlass_nvfp4_accumulate(
    const float* both, const void* scale, const float* global, const float* token,
    const void* bias, float* acc, void* out, Index columns, Index rows) {
    Index row = Index(blockIdx.z) * 65535 + blockIdx.y;
    Index col = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || col >= columns) return;
    Index p = row * (2 * columns) + col;
    Index i = row * columns + col;
    float value = (both[p] + 4.f * both[p + columns]) * read<SCALE>(scale, col);
    if (!FIRST) value += acc[i];
    if (LAST) {
        value *= *global;
        if (token) value *= token[row];
        if (bias) value += read<BIAS>(bias, col);
        write(out, i, value);
    } else acc[i] = value;
}
#endif
