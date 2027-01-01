// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Contract: docs/tetra.md#fused-cuda-decoder (modes: 0 contiguous, 1 row-strided, 2 leading strides)

#if TYPE == 0
using Scalar = float;
__device__ float load(Scalar x) { return x; }
__device__ Scalar store(float x) { return x; }
#else
using Scalar = unsigned short;
__device__ float load(Scalar x) {
#if TYPE == 1
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(x));
    return v;
#else
    return __uint_as_float(unsigned(x) << 16);
#endif
}
__device__ Scalar store(float x) {
    Scalar v;
#if TYPE == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(x));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(v) : "f"(x));
#endif
    return v;
}
#endif

constexpr int CHUNK = K & -K;
constexpr int MIX = K / CHUNK;
constexpr int WORDS = K / 24;
constexpr int TAIL = K % 24;
constexpr int THREADS = 128;
constexpr int SPLIT = THREADS / TILE;

// Up to sixteen compressed leading dimensions resolve each row's storage
// offset inside the kernel instead of staging a contiguous activation copy.
struct TetraRowLayout {
    long long dims[16];
    long long strides[16];
    int ndims;
    bool negative_input;
    bool negative_bias;
};

extern "C" __global__ void cutlass_tetra_forward(
    const Scalar* x, const unsigned char* codes, const float* scales,
    const float* gains, const float* tail, const float* signs, const float* small,
    const int* prefixes, const int* suffixes, const int* branches, const int* ranks,
    const float* values, const int* order, const float* bias, Scalar* out,
    long long rows, long long cols, long long bias_stride,
    long long x_stride_row, long long x_stride_col,
    TetraRowLayout layout) {
    __shared__ float rotated[BM * K];
    __shared__ float partial[BM * THREADS];
    int tid = threadIdx.x;
    int tiles = (cols + TILE - 1) / TILE;
    long long row = (blockIdx.x / tiles) * (long long)BM;
    long long col = (blockIdx.x % tiles) * (long long)TILE + tid % TILE;
#if MODE == 2
    // Non-viewable leading dimensions: resolve each row's storage offset once
    // from the leading shape and stride scalars, then rotate the row.
    for (int m = 0; m < BM; ++m) {
        long long r = row + m;
        long long base = 0;
        if (r < rows) {
            long long rem = r;
            for (int d = 0; d < layout.ndims; ++d) {
                base += (rem % layout.dims[d]) * layout.strides[d];
                rem /= layout.dims[d];
            }
        }
        for (int column = tid; column < K; column += THREADS) {
            int i = m * K + column;
            float v = r < rows ? load(x[base + column * x_stride_col]) * signs[column] : 0.f;
            #pragma unroll
            for (int bit = 1; bit < CHUNK && bit < 32; bit *= 2) {
                float other = __shfl_xor_sync(__activemask(), v, bit);
                v = (column & bit) ? other - v : v + other;
            }
            rotated[i] = v;
        }
    }
#else
    // Within each power-of-two chunk, warp shuffles cover the low five bits.
    for (int i = tid; i < BM * K; i += THREADS) {
#if MODE == 0
        float v = row + i / K < rows ? load(x[row * K + i]) * signs[i % K] : 0.f;
#else
        int local_row = i / K;
        int column = i - local_row * K;
        float v = row + local_row < rows
            ? load(x[(row + local_row) * x_stride_row + column * x_stride_col]) * signs[column]
            : 0.f;
#endif
        #pragma unroll
        for (int bit = 1; bit < CHUNK && bit < 32; bit *= 2) {
            float other = __shfl_xor_sync(__activemask(), v, bit);
            v = (i & bit) ? other - v : v + other;
        }
        rotated[i] = v;
    }
#endif
    __syncthreads();
    for (int bit = 32; bit < CHUNK; bit *= 2) {
        for (int i = tid; i < BM * K / 2; i += THREADS) {
            int j = i + (i & -bit);
            float a = rotated[j], b = rotated[j + bit];
            rotated[j] = a + b;
            rotated[j + bit] = a - b;
        }
        __syncthreads();
    }
    // Finish the dense chunk mix before overwriting its source rows.
    const float norm = 1.f / sqrtf(float(CHUNK));
    if (MIX == 1) {
        for (int i = tid; i < BM * K; i += THREADS) rotated[i] *= norm;
    } else {
        constexpr int ITEMS = (BM * K + THREADS - 1) / THREADS;
        float mixed[ITEMS];
        #pragma unroll
        for (int item = 0; item < ITEMS; ++item) {
            int i = tid + item * THREADS;
            if (i < BM * K) {
                int base = (i / K) * K + i % CHUNK;
                float v = 0.f;
                #pragma unroll 1
                for (int j = 0; j < MIX; ++j)
                    v += (rotated[base + j * CHUNK] * norm) * small[(i % K / CHUNK) * MIX + j];
                mixed[item] = v;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int item = 0; item < ITEMS; ++item) {
            int i = tid + item * THREADS;
            if (i < BM * K) rotated[i] = mixed[item];
        }
    }
    __syncthreads();

    int split = tid / TILE;
    float acc[BM] = {};
    if (col < cols) {
        for (int block = split; block < WORDS; block += SPLIT) {
            const unsigned char* p = codes + 6 * (col * WORDS + block);
            int parity = p[0] & 1, r = (p[0] >> 1) & 1, s = p[0] >> 2;
            int i1 = (p[1] >> 1) | ((p[2] & 15) << 7);
            int i2 = p[3] | ((p[4] & 7) << 8);
            int i3 = (p[4] >> 4) | ((p[5] & 127) << 4);
            int branch = branches[16 * s + (p[2] >> 4)];
            int pattern[3] = {prefixes[2 * s + (p[1] & 1)], branch & 255,
                              suffixes[2 * (branch >> 8) + ((p[4] >> 3) & 1)]};
            unsigned rank[3] = {unsigned(ranks[2048 * r + i1]),
                                unsigned(ranks[i2 + (i2 >= 1240 ? 808 : 0)]),
                                unsigned(ranks[2048 * (parity ^ r ^ (i2 >= 1240)) + i3])};
            float point[24], sq = 0.f;
            #pragma unroll
            for (int j = 0; j < 24; ++j) {
                int bit = (pattern[j / 8] >> (j % 8)) & 1;
                int pos = (rank[j / 8] >> (4 * (j % 8))) & 15;
                point[j] = values[(parity + 2 * bit) * 8 + pos];
                sq += point[j] * point[j];
            }
            float gain = gains[p[5] >> 7] / sqrtf(fmaxf(sq, 1.f));
            #pragma unroll
            for (int j = 0; j < 24; ++j) {
                float weight = point[j] * gain * scales[col];
                #pragma unroll
                for (int m = 0; m < BM; ++m)
                    acc[m] += rotated[m * K + block * 24 + order[j]] * weight;
            }
        }
        if (!split) {
            for (int j = 0; j < TAIL; ++j) {
                float w = tail[col * TAIL + j];
                #pragma unroll
                for (int m = 0; m < BM; ++m) acc[m] += rotated[m * K + WORDS * 24 + j] * w;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) partial[m * THREADS + tid] = acc[m];
    __syncthreads();
    if (!split && col < cols) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float total = acc[m];
            #pragma unroll
            for (int j = 1; j < SPLIT; ++j) total += partial[m * THREADS + j * TILE + tid];
            // The projection is linear. Apply view signs before the single bias addition.
            if (layout.negative_input) total = -total;
            if (bias) {
                float b = bias[col * bias_stride];
                total += layout.negative_bias ? -b : b;
            }
            if (row + m < rows) out[(row + m) * cols + col] = store(total);
        }
    }
}
