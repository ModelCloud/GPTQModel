// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
struct __align__(VEC * 2) HalfPack { unsigned short v[VEC]; };
struct __align__(VEC * 4) FloatPack { float v[VEC]; };

extern "C" __global__ void cutlass_lora_tile(
    const float* base, const float* projection, const unsigned short* b,
    unsigned short* out, int cols, int pitch) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    const int row = blockIdx.y * ROWS;
    FloatPack sum[ROWS] = {};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        HalfPack w = *(const HalfPack*)(b + k * pitch + col);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            float f;
            asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(w.v[j]));
            #pragma unroll
            for (int i = 0; i < ROWS; ++i)
                sum[i].v[j] += projection[(row + i) * 16 + k] * f;
        }
    }
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        FloatPack residual = *(const FloatPack*)(base + (row + i) * cols + col);
        HalfPack result;
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            float f = residual.v[j] + sum[i].v[j];
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result.v[j]) : "f"(f));
        }
        *(HalfPack*)(out + (row + i) * pitch + col) = result;
    }
}
