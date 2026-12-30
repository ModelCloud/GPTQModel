// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_fp16.h>

__device__ inline __half unpack_half(unsigned short bits) {
    return __ushort_as_half(bits);
}

__device__ inline unsigned short pack_half(double value) {
    return __half_as_ushort((__half)value);
}

#if PROJECT
extern "C" __global__ void cutlass_lora_project(
    const unsigned short* x, const unsigned short* a, double* projection, int row_stride) {
    int rank = blockIdx.x;
    double sum = 0.0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int k = i * 256 + threadIdx.x;
        sum += __half2float(unpack_half(x[k]))
             * __half2float(unpack_half(a[row_stride == 1 ? rank * 4096 + k : k * 16 + rank]));
    }
    __shared__ double partial[8];
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor(sum, d, 32);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double a0 = partial[0] + partial[4];
        double a2 = partial[2] + partial[6];
        double a1 = partial[1] + partial[5];
        double a3 = partial[3] + partial[7];
        projection[rank] = (a0 + a2) + (a1 + a3);
    }
}
#else
extern "C" __global__ void cutlass_lora_add(
    const float* base, const double* projection, const unsigned short* b, unsigned short* out) {
    int col = blockIdx.x * 64 + threadIdx.x;
    double delta = 0.0;
    #pragma unroll
    for (int k = 0; k < 16; ++k)
        delta += projection[k] * __half2float(unpack_half(b[k * 4096 + col]));
    out[col] = pack_half((double)base[col] + delta);
}
#endif
