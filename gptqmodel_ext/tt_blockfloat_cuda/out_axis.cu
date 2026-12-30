// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Packed out-axis projection. Contract: docs/tenstorrent.md.
using Index = long long;
using Byte = unsigned char;
#if TYPE == 0
using Scalar = float;
#else
using Scalar = unsigned short;
#endif

__device__ float read_scalar(Scalar raw) {
#if TYPE == 0
    return raw;
#elif TYPE == 1
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(raw));
    return f;
#else
    return __uint_as_float(unsigned(raw) << 16);
#endif
}

__device__ Scalar narrow(float value) {
#if TYPE == 0
    return value;
#else
    unsigned short raw;
#if TYPE == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(raw) : "f"(value));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(raw) : "f"(value));
#endif
    return raw;
#endif
}

// The lowest two exponent bins are FP32 subnormals.
__device__ float scale(int e) {
    return __uint_as_float(e < -126 ? (e == -127 ? 0x400000u : 0x200000u) : unsigned(e + 127) << 23);
}

extern "C" __global__ void cutlass_tt_out_axis(
    const Scalar* x, const Byte* codes, const signed char* exps,
    float* out, Index k, Index n, Index xm, Index xk, int splits, int neg) {
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;
    // A warp owns a slice of K and two adjacent output channels per lane.
    Index col = Index(blockIdx.x) * 64 + 2 * lane;
    Index start = Index(blockIdx.y) * 128 + warp * 16;
    float acc[ROWS][2] = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        Index p = start + i;
        if (p < k && col < n) {
            Index offset = p * n + col;
            float factor = scale(exps[offset / 16]) * (1.f / (1 << (BITS - 2)));
#if BITS == 4
            int pair = codes[offset / 2];
            float a = ((pair & 15) - 7) * factor;
            float b = ((pair >> 4) - 7) * factor;
#else
            float a = (int(codes[offset]) - 127) * factor;
            float b = (int(codes[offset + 1]) - 127) * factor;
#endif
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float value = read_scalar(x[r * xm + p * xk]);
                acc[r][0] += value * a;
                acc[r][1] += value * b;
            }
        }
    }
    __shared__ float2 sums[ROWS][8][32];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
        sums[r][warp][lane] = make_float2(acc[r][0], acc[r][1]);
    __syncthreads();
    if (warp < ROWS && col < n) {
        float2 pair = {};
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            pair.x += sums[warp][w][lane].x;
            pair.y += sums[warp][w][lane].y;
        }
        if (neg) { pair.x = -pair.x; pair.y = -pair.y; }
        Index offset = (Index(warp) * splits + blockIdx.y) * n + col;
        *(float2*)(out + offset) = pair;
    }
}

extern "C" __global__ void cutlass_tt_out_axis_sum(
    const float* partial, const float* bias, Scalar* out, Index n, Index bs, int splits) {
    Index row = blockIdx.y;
    Index col = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n) return;
    float value = 0.f;
    for (int p = 0; p < splits; ++p) value += partial[(row * splits + p) * n + col];
    if (bias) value += bias[col * bs];
    out[row * n + col] = narrow(value);
}
