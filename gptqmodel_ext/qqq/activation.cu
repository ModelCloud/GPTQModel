// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#if TYPE == 0
using Scalar = float;
#else
using Scalar = unsigned short;
#endif

__device__ float read_value(Scalar x) {
#if TYPE == 0
    return x;
#elif TYPE == 1
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(x));
    return f;
#else
    return __uint_as_float(unsigned(x) << 16);
#endif
}

extern "C" __global__ void __launch_bounds__(THREADS) cutlass_qqq_quantize(
    const Scalar* x, signed char* codes, float* scales, int width) {
    long long base = (long long)blockIdx.x * width;
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    unsigned peak = 0;
    float values[ITEMS];
    struct __align__(sizeof(Scalar) * VEC) Input { Scalar v[VEC]; };
    struct __align__(VEC) Output { signed char v[VEC]; };
    // Positive FP32 bit patterns sort by magnitude, with NaNs above infinity.
    #pragma unroll
    for (int i = 0; i < ITEMS; i += VEC) {
        int col = threadIdx.x * VEC + i * THREADS;
        Input input = {};
        if (col < width) input = *(const Input*)(x + base + col);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            values[i + j] = read_value(input.v[j]);
            peak = max(peak, __float_as_uint(values[i + j]) & 0x7fffffffu);
        }
    }
    __shared__ unsigned maxima[THREADS / 32];
    peak = __reduce_max_sync(0xffffffff, peak);
    if (!lane) maxima[warp] = peak;
    __syncthreads();
    peak = __reduce_max_sync(0xffffffff, lane < THREADS / 32 ? maxima[lane] : 0u);
    float scale = peak ? __uint_as_float(peak) * (1.f / 127.f) : 1.f;
    if (scale == 0.f) scale = __uint_as_float(1);
    if (!threadIdx.x) scales[blockIdx.x] = scale;
    #pragma unroll
    for (int i = 0; i < ITEMS; i += VEC) {
        int col = threadIdx.x * VEC + i * THREADS;
        if (col < width) {
            Output result;
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                float value = __fdiv_rn(values[i + j], scale);
                result.v[j] = __float2int_rn(fminf(127.f, fmaxf(-128.f, value)));
            }
            *(Output*)(codes + base + col) = result;
        }
    }
}
