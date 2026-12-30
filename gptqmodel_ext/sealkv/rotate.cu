// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;
#if TYPE == 0
using Scalar = float;
#else
using Scalar = unsigned short;
#endif
__device__ float read(Scalar v) {
#if TYPE == 0
    return v;
#elif TYPE == 1
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
#else
    return __uint_as_float(unsigned(v) << 16);
#endif
}

// A warp handles one row, first across lanes and then across registers.
extern "C" __global__ void cutlass_sealkv_rotate_pair(
    const Scalar* keys, const Scalar* values, const float* signs, float* out,
    Index rows, Index batches, Index heads, Index tokens,
    Index sg, Index sb, Index sh, Index st, Index sd) {
    Index row = Index(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x % 32;
    Index offset = row * D;
#if STRIDED
    Index b = row / tokens / heads;
    offset = b / batches * sg + b % batches * sb + row / tokens % heads * sh + row % tokens * st;
#endif
    constexpr int count = (D + 31) / 32;
    float v[count];
    auto input = blockIdx.y ? values : keys;
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        int col = i * 32 + lane;
        v[i] = col < D ? read(input[offset + col * (STRIDED ? sd : 1)]) : 0.f;
        #pragma unroll
        for (int s = 1; s < 32 && s < D; s *= 2) {
            float partner = __shfl_xor_sync(0xffffffff, v[i], s);
            v[i] = lane & s ? partner - v[i] : v[i] + partner;
        }
    }
    #pragma unroll
    for (int s = 1; s < count; s *= 2) {
        #pragma unroll
        for (int i = 0; i < count; ++i) {
            if (!(i & s)) {
                float a = v[i], b = v[i + s];
                v[i] = a + b;
                v[i + s] = a - b;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        int col = i * 32 + lane;
        if (col < D) out[(row + blockIdx.y * rows) * D + col] = v[i] * SCALE * signs[col];
    }
}
