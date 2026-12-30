// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

__device__ float unpack(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ unsigned short pack(double value) {
    unsigned short bits;
    asm("cvt.rn.f16.f64 %0, %1;" : "=h"(bits) : "d"(value));
    return bits;
}

#if PROJECT
extern "C" __global__ void cutlass_lora_project(
    const unsigned short* x, const unsigned short* a, double* projection, int row_stride) {
    int rank = blockIdx.x;
    double sum = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int k = i * 256 + threadIdx.x;
        sum += unpack(x[k]) * unpack(a[row_stride == 1 ? rank * 4096 + k : k * 16 + rank]);
    }
    __shared__ double partial[8];
    #pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x < 8) {
        sum = partial[threadIdx.x];
        #pragma unroll
        for (int d = 4; d; d /= 2) sum += __shfl_xor_sync(255, sum, d);
        if (!threadIdx.x) projection[rank] = sum;
    }
}
#else
extern "C" __global__ void cutlass_lora_add(
    const float* base, const double* projection, const unsigned short* b, unsigned short* out) {
    int col = blockIdx.x * 64 + threadIdx.x;
    double delta = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k)
        delta += projection[k] * unpack(b[k * 4096 + col]);
    out[col] = pack(base[col] + delta);
}
#endif
