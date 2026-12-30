// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Repair only nonfinite entries. A block scans 256 outputs then cooperates
// on each failed dot product, preserving all finite output bits.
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

__device__ Scalar cast_value(double x) {
#if TYPE == 0
    return float(x);
#elif TYPE == 1
    Scalar value;
    asm("cvt.rn.f16.f64 %0, %1;" : "=h"(value) : "d"(x));
    return value;
#else
    Scalar value;
#if __CUDA_ARCH__ >= 900
    asm("cvt.rn.bf16.f64 %0, %1;" : "=h"(value) : "d"(x));
#else
    // cvt.rn.bf16.f64 requires sm_90.  On sm_80/sm_89 convert through float
    // and round to bf16 with the same round-to-nearest-even rule PyTorch uses.
    float f;
    asm("cvt.rn.f32.f64 %0, %1;" : "=f"(f) : "d"(x));
    unsigned bits = __float_as_uint(f);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        unsigned top = bits >> 16;
        if (bits & 0x007fffffu) top |= 0x0040u;
        value = (unsigned short)top;
    } else {
        unsigned lsb = (bits >> 16) & 1u;
        value = (unsigned short)((bits + 0x7fffu + lsb) >> 16);
    }
#endif
    return value;
#endif
}

extern "C" __global__ void cutlass_hadamard_repair(
        const Scalar* original, const Scalar* factor, Scalar* output,
        long long count, int width, int inner, long long s0, long long s1, double scale) {
    int lane = threadIdx.x & 31;
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    bool bad = index < count && !isfinite(read_value(output[index]));
    if (!__syncthreads_or(bad)) return;
    __shared__ unsigned failures[8];
    __shared__ double partial[8];
    unsigned mask = __ballot_sync(0xffffffff, bad);
    if (!lane) failures[threadIdx.x / 32] = mask;
    __syncthreads();
    int shift = __ffs(inner) - 1;
    for (int warp = 0; warp < 8; ++warp) {
        unsigned failed = failures[warp];
        while (failed) {
            long long dst = index - threadIdx.x + warp * 32 + __ffs(failed) - 1;
            int offset = dst % width;
            long long base = dst - offset;
            int walsh = offset & (inner - 1);
            double sum = 0;
            for (int col = threadIdx.x; col < width; col += 256) {
                double x = read_value(original[base + col]);
                double f = read_value(factor[(offset >> shift) * s0 + (col >> shift) * s1]);
                sum += (__popc(col & walsh) & 1 ? -x : x) * f;
            }
            for (int step = 16; step; step /= 2)
                sum += __shfl_down_sync(0xffffffff, sum, step);
            if (!lane) partial[threadIdx.x / 32] = sum;
            __syncthreads();
            if (threadIdx.x == 0) {
                double total = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) total += partial[i];
                output[dst] = cast_value(total * scale);
            }
            __syncthreads();
            failed &= failed - 1;
        }
    }
}
