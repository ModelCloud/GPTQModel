// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

// Dispatch contract: docs/native-runtime.md#compiled-int4-projection
using scalar = unsigned short;

template<bool IsBfloat = BF16>
__device__ float wide(scalar x) {
    if constexpr (IsBfloat) {
        return __uint_as_float(unsigned(x) << 16);
    }
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(x));
    return value;
}

__device__ scalar narrow(float value) {
    scalar result;
#if BF16
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
#else
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
#endif
    return result;
}

// One grid spans either two or three projections. The views can have
// different group maps and row strides, even within a shared allocation.
#define LEAF(i) const unsigned* w##i, const unsigned* z##i, const scalar* s##i, \
    const int* g##i, const scalar* b##i, int width##i, int count##i, int ws##i, int zs##i, int ss##i
#define SELECT(t) (blockIdx.z == 0 ? t##0 : (blockIdx.z == 1 ? t##1 : t##2))

extern "C" __global__ void cutlass_project_int4(
    LEAF(0), LEAF(1), LEAF(2), const scalar* x, scalar* out, int k, int n, int m) {
#if SMALL
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= SELECT(width)) return;
#else
    int lane = threadIdx.x % 32;
    int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 8;
    if (tile >= SELECT(width)) return;
    int col = tile + lane / 4;
#endif
    int offset = blockIdx.z == 0 ? 0 : (blockIdx.z == 1 ? width0 : width0 + width1);
    const unsigned* weights = SELECT(w);
    const unsigned* zeros = SELECT(z);
    const scalar* scales = SELECT(s);
    const int* groups = SELECT(g);
#if SMALL
    float acc = 0;
    for (int base = 0; base < k; base += 8) {
        unsigned word = weights[base / 8 * SELECT(ws) + col];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = base + j;
            int group = groups[row];
            if (group < 0) group += SELECT(count);
            if (unsigned(group) >= unsigned(SELECT(count))) group = 0;  // Validated at load.
            unsigned zero = zeros[group * SELECT(zs) + col / 8];
            int code = (word >> (4 * j)) & 15;
            int zp = (zero >> (4 * (col % 8))) & 15;
            scalar value = narrow((code - zp) * wide<SCALE_BF16>(scales[group * SELECT(ss) + col]));
            acc = fmaf(wide(x[blockIdx.y * k + row]), wide(value), acc);
        }
    }
    out[blockIdx.y * n + offset + col] = narrow(SELECT(b) ? acc + wide(SELECT(b)[col]) : acc);
#else
    // One warp computes a 16 x 8 output tile. Decode B into the column
    // fragment registers, retaining FP32 accumulators across K tiles.
    int row = blockIdx.y * 16 + lane / 4;
    // Bound tensor-core truncation on long reductions by accumulating each
    // MMA fragment into a separate round-to-nearest FP32 running sum.
    float sum[4] = {};
    for (int base = 0; base < k; base += 16) {
        unsigned a[4] = {}, b[2] = {};
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int inner = base + half * 8 + 2 * (lane % 4);
            if (inner >= k) continue;
            unsigned word = weights[inner / 8 * SELECT(ws) + col];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int idx = inner + j;
                int group = groups[idx];
                if (group < 0) group += SELECT(count);
                if (unsigned(group) >= unsigned(SELECT(count))) group = 0;
                unsigned zero = zeros[group * SELECT(zs) + col / 8];
                int code = (word >> (4 * (idx % 8))) & 15;
                int zp = (zero >> (4 * (col % 8))) & 15;
                scalar val = narrow((code - zp) * wide<SCALE_BF16>(scales[group * SELECT(ss) + col]));
                b[half] |= unsigned(val) << (16 * j);
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int y = row + 8 * r;
                    if (y < m) a[2 * half + r] |= unsigned(x[y * k + idx]) << (16 * j);
                }
            }
        }
        float d[4] = {};
#if BF16
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
#else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
#endif
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        #pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] += d[i];
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int y = row + 8 * (i / 2);
        int c = tile + 2 * (lane % 4) + i % 2;
        if (y < m) out[y * n + offset + c] = narrow(SELECT(b) ? sum[i] + wide(SELECT(b)[c]) : sum[i]);
    }
#endif
}

// The flat column grid has no idle KV blocks when Q is much wider.
#undef SELECT
#define SELECT(t) (part == 0 ? t##0 : (part == 1 ? t##1 : t##2))
#define INPUTS \
    int part = absolute < width0 ? 0 : (absolute < width0 + width1 ? 1 : 2); \
    int c = absolute - (part == 0 ? 0 : (part == 1 ? width0 : width0 + width1))

__device__ __forceinline__ scalar decode_lane(unsigned word, unsigned zero, int c, int j, scalar scale) {
    int code = (word >> (4 * j)) & 15;
    int zp = (zero >> (4 * (c % 8))) & 15;
    return narrow((code - zp) * wide<SCALE_BF16>(scale));
}

// Block warps cooperate on 32 columns, each consuming a different K stripe.
// Reuse each decoded value across up to eight tokens before the shared reduction.
extern "C" __global__ void cutlass_project_stripes(
    LEAF(0), LEAF(1), LEAF(2), const scalar* x, scalar* out, int k, int n, int m) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int absolute = blockIdx.x * 32 + lane;
    INPUTS;
    constexpr int rows = STRIPE_ROWS;
    constexpr int warps = STRIPE_WARPS;
    static_assert(rows > 0 && rows <= warps, "One reduction warp required per output row");
    __shared__ float partial[rows][warps][32];
    float acc[rows] = {};
    if (absolute < n) {
        for (int base = warp * 8; base < k; base += warps * 8) {
            unsigned word = SELECT(w)[base / 8 * SELECT(ws) + c];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int group = SELECT(g)[base + j];
                if (group < 0) group += SELECT(count);
                if (unsigned(group) >= unsigned(SELECT(count))) group = 0;
                float value = wide(decode_lane(word, SELECT(z)[group * SELECT(zs) + c / 8],
                                               c, j, SELECT(s)[group * SELECT(ss) + c]));
                #pragma unroll
                for (int r = 0; r < rows; ++r) {
                    int row = blockIdx.y * rows + r;
                    if (row < m) acc[r] = fmaf(value, wide(x[row * k + base + j]), acc[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < rows; ++r) partial[r][warp][lane] = acc[r];
    __syncthreads();
    int row = blockIdx.y * rows + warp;
    if (warp < rows && row < m && absolute < n) {
        float sum = 0;
        #pragma unroll
        for (int i = 0; i < warps; ++i) sum += partial[warp][i][lane];
        out[row * n + absolute] = narrow(SELECT(b) ? sum + wide(SELECT(b)[c]) : sum);
    }
}

// Stage one contiguous column tile for all M rows of the tensor-core GEMM.
extern "C" __global__ void cutlass_project_stage(
    LEAF(0), LEAF(1), LEAF(2), scalar* tile, scalar* bias, int start, int width, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    int absolute = start + i;
    INPUTS;
    if (bias && blockIdx.y == 0) bias[i] = SELECT(b)[c];
    for (int base = blockIdx.y * 8; base < k; base += gridDim.y * 8) {
        unsigned word = SELECT(w)[base / 8 * SELECT(ws) + c];
        // Canonical groups share a scale and zero across the entire word.
        // Check the actual map, including shuffled and boundary-spanning words.
        const int* ids = SELECT(g) + base;
        int first = ids[0];
        int different = 0;
        #pragma unroll
        for (int j = 1; j < 8; ++j) different |= first ^ ids[j];
        if (!different && unsigned(first) < unsigned(SELECT(count))) {
            unsigned zero = SELECT(z)[first * SELECT(zs) + c / 8];
            scalar scale = SELECT(s)[first * SELECT(ss) + c];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                tile[(base + j) * width + i] = decode_lane(word, zero, c, j, scale);
            continue;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int group = SELECT(g)[base + j];
            if (group < 0) group += SELECT(count);
            if (unsigned(group) >= unsigned(SELECT(count))) group = 0;
            tile[(base + j) * width + i] = decode_lane(word, SELECT(z)[group * SELECT(zs) + c / 8],
                                                       c, j, SELECT(s)[group * SELECT(ss) + c]);
        }
    }
}

// Preserve the activation rounding boundary before the gated product.
extern "C" __global__ void cutlass_project_silu(const scalar* pair, scalar* out, int width, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int j = i + (i / width) * width;
    float gate = wide(pair[j]);
    scalar activation = narrow(gate / (1.0f + expf(-gate)));
    out[i] = narrow(wide(activation) * wide(pair[j + width]));
}
