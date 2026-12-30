// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

// Each warp publishes a lexicographic minimum of (ordered cost, index).
__device__ unsigned minimum(unsigned x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffff, x);
#else
    #pragma unroll
    for (int d = 16; d; d /= 2) x = min(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
#endif
}

extern "C" __global__ void cutlass_llvq_shortlist(const float* costs, long long* result) {
    constexpr int threads = 256, items = 4096 / threads;
    int tid = threadIdx.x, lane = tid % 32;
    long long row = blockIdx.x;
    unsigned keys[items];
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        float cost = costs[row * 4096 + i * threads + tid];
        unsigned bits = cost == 0.f ? 0u : __float_as_uint(cost);
        keys[i] = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
    }
    __shared__ unsigned best[threads / 32], index[threads / 32];
    for (int k = 0; k < K; ++k) {
        unsigned local = ~0u, pos = ~0u;
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            if (keys[i] < local) {
                local = keys[i];
                pos = i * threads + tid;
            }
        }
        unsigned warp = minimum(local);
        unsigned idx = minimum(local == warp ? pos : ~0u);
        if (!lane) {
            best[tid / 32] = warp;
            index[tid / 32] = idx;
        }
        __syncthreads();
        unsigned value = lane < threads / 32 ? best[lane] : ~0u;
        unsigned low = minimum(value);
        unsigned winner = minimum(lane < threads / 32 && value == low ? index[lane] : ~0u);
        __syncthreads();
        if (!tid) result[row * K + k] = winner;
        #pragma unroll
        for (int i = 0; i < items; ++i)
            if (winner == i * threads + tid) keys[i] = ~0u;
    }
}
