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

// W4A and QQQ share the exact FP32 absolute maximum and 64-bit row addressing.
#ifdef W4AFP8
#define cutlass_qqq_quantize cutlass_w4a_quantize
#endif

extern "C" __global__ void __launch_bounds__(THREADS) cutlass_qqq_quantize(
    const Scalar* x, signed char* codes, float* scales, int width,
    long long row_stride, long long col_stride, long long outer_stride) {
    // Input may be a strided view; output codes are always row-major contiguous.
    // A higher-rank strided input is split into a 2-D grid whose y dimension
    // walks the collapsed outer dimensions, so no contiguous copy is needed.
    long long outer = (long long)blockIdx.y;
    long long row = outer * (long long)gridDim.x + (long long)blockIdx.x;
    long long in_base = outer * outer_stride + (long long)blockIdx.x * row_stride;
    long long out_base = row * (long long)width;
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
        if (col < width) {
#if VEC == 1
            input.v[0] = x[in_base + (long long)col * col_stride];
#else
            input = *(const Input*)(x + in_base + col);
#endif
        }
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            values[i + j] = read_value(input.v[j]);
#if QQQ_NEGATIVE_VIEW
            // A raw pointer omits PyTorch's logical sign. Apply it before
            // asymmetric INT8 saturation without materializing the input.
            values[i + j] = -values[i + j];
#endif
            peak = max(peak, __float_as_uint(values[i + j]) & 0x7fffffffu);
        }
    }
    __shared__ unsigned maxima[THREADS / 32];
    peak = __reduce_max_sync(0xffffffff, peak);
    if (!lane) maxima[warp] = peak;
    __syncthreads();
    peak = __reduce_max_sync(0xffffffff, lane < THREADS / 32 ? maxima[lane] : 0u);
#ifdef W4AFP8
    float scale = __uint_as_float(peak) * (1.f / 448.f);
    if (scale == 0.f) scale = 1.f;
#else
    float scale = peak ? __uint_as_float(peak) * (1.f / 127.f) : 1.f;
    if (scale == 0.f) scale = __uint_as_float(1);
#endif
    if (!threadIdx.x) scales[row] = scale;
    #pragma unroll
    for (int i = 0; i < ITEMS; i += VEC) {
        int col = threadIdx.x * VEC + i * THREADS;
        if (col < width) {
            Output result;
#ifdef W4AFP8
            // Direct conversion avoids double rounding through FP16 on Ada.
            #pragma unroll
            for (int j = 0; j < VEC; j += 2) {
                float lo = __fdiv_rn(values[i + j], scale);
                float hi = VEC == 1 ? 0.f : __fdiv_rn(values[i + j + 1], scale);
                unsigned short pair;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(hi), "f"(lo));
                result.v[j] = pair;
                if (VEC != 1) result.v[j + 1] = pair >> 8;
            }
#else
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                float value = __fdiv_rn(values[i + j], scale);
                result.v[j] = __float2int_rn(fminf(127.f, fmaxf(-128.f, value)));
            }
#endif
            *(Output*)(codes + out_base + col) = result;
        }
    }
}
