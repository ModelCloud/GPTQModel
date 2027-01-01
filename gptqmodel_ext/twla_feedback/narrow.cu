// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

struct __align__(4 * VEC) Input { float v[VEC]; };
struct __align__(2 * VEC) Output { unsigned short v[VEC]; };

// Each block handles one row irrespective of width. Only the output and
// the per-row exception flag are stored in device memory.
extern "C" __global__ void cutlass_twla_narrow(
    const float* input, unsigned short* output, bool* wide,
    long long width, long long row_stride, long long column_stride) {
    long long row = blockIdx.x;
    int exceptional = 0;
    #pragma unroll 4
    for (long long col = threadIdx.x * VEC; col < width; col += blockDim.x * VEC) {
        const Input* src = (const Input*)(input + row * row_stride + col * column_stride);
#if VEC == 4
        Input values;
        // Avoid displacing resident weights when streaming wide activation rows.
        asm("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
            : "=f"(values.v[0]), "=f"(values.v[1]), "=f"(values.v[2]), "=f"(values.v[3])
            : "l"(src));
#else
        Input values = *src;
#endif
        Output result;
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            float value = values.v[j];
#if TWLA_NEGATIVE_VIEW
            // The raw input pointer does not carry the logical sign bit.
            value = -value;
#endif
            unsigned short half;
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(half) : "f"(value));
            result.v[j] = half;
            unsigned magnitude = half & 0x7fff;
            exceptional |= (magnitude == 0x7c00) | (!magnitude && value != 0.f);
        }
        *(Output*)(output + row * width + col) = result;
    }
    int any = __syncthreads_or(exceptional);
    if (!threadIdx.x) wide[row] = any;
}
