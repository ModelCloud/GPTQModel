// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

__device__ float sum(float v) {
    #pragma unroll
    for (int d = 16; d; d /= 2) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

// One warp keeps a narrow FP32 sketch in registers across all projections.
extern "C" __global__ void cutlass_leapquant_sketch(const float* x, float* y) {
    long long base = (long long)blockIdx.x * K * N;
    constexpr int rows = (K + 31) / 32;
    float basis[N][rows], reference;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float v[rows];
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            int k = threadIdx.x + 32 * r;
            v[r] = k < K ? x[base + k * N + j] : 0.f;
        }
        #pragma unroll
        for (int i = 0; i < j; ++i) {
            float dot = 0.f;
            #pragma unroll
            for (int r = 0; r < rows; ++r) dot += v[r] * basis[i][r];
            dot = sum(dot);
            #pragma unroll
            for (int r = 0; r < rows; ++r) v[r] -= dot * basis[i][r];
        }
        float norm = 0.f;
        #pragma unroll
        for (int r = 0; r < rows; ++r) norm += v[r] * v[r];
        norm = sqrtf(sum(norm));
        if (!j) reference = norm;
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            int k = threadIdx.x + 32 * r;
            float b = norm > reference * 1.e-6f ? v[r] / fmaxf(norm, 1.e-12f) : 0.f;
            basis[j][r] = b;
            if (k < K) y[base + k * N + j] = b;
        }
    }
}
