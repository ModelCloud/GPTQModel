// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

struct __align__(2 * VEC) Pack { unsigned short data[VEC]; };

extern "C" __global__ void __launch_bounds__(THREADS) cutlass_fp8_prescale(
    const unsigned short* x, unsigned short* scaled, float* restore,
    int width, long long stride, float safe, float factor, float limit) {
    const long long row = blockIdx.x;
    const int tid = threadIdx.x;
    Pack values[PACKS];
    unsigned flags = 0;
    // Track an unsafe finite value, infinity/NaN, and a withheld term.
    #pragma unroll
    for (int i = 0; i < PACKS; ++i) {
        int col = (tid + i * THREADS) * VEC;
        Pack v = {};
        if (col < width) v = *(const Pack*)(x + row * stride + col);
        values[i] = v;
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            float a = __uint_as_float(unsigned(v.data[j] & 0x7fff) << 16);
            flags |= (a > safe) | ((!isfinite(a)) << 1) | (((a > 0) && (a < limit)) << 2);
        }
    }
    __shared__ unsigned partial[THREADS / 32];
    int lane = tid % 32;
    flags = __reduce_or_sync(0xffffffff, flags);
    if (!lane) partial[tid / 32] = flags;
    __syncthreads();
    flags = __reduce_or_sync(0xffffffff, lane < THREADS / 32 ? partial[lane] : 0u);
    bool shift = (flags & 3) == 1;
    if (!tid) restore[row] = shift ? (flags & 4 ? -factor : factor) : 1.f;
    #pragma unroll
    for (int i = 0; i < PACKS; ++i) {
        int col = (tid + i * THREADS) * VEC;
        Pack v = values[i];
        if (shift) {
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                // Keep BF16 values packed across the reduction. Early FP32 expansion spills.
                unsigned short raw;
                asm volatile("mov.b16 %0, %1;" : "=h"(raw) : "h"(v.data[j]));
                float f = __uint_as_float(unsigned(raw) << 16);
                float y = (f != 0 && fabsf(f) < limit) ? 0.f : f * (1.f / factor);
                asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(v.data[j]) : "f"(y));
            }
        }
        if (col < width) *(Pack*)(scaled + row * width + col) = v;
    }
}
