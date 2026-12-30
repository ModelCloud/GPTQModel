// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Byte = unsigned char;

__device__ __forceinline__ unsigned weight(
        const unsigned short* high, const Byte* mid, const Byte* tail,
        const unsigned* table, int k, int n, int K, int N, unsigned base, unsigned tag) {
#if LAYOUT == -2
    int tile = (k / 64) * (N / 64) + n / 64;
    int offset = tile * 4096 + k % 64 * 64 + n % 64;
    int group = tile * 32 + k % 64 / 8 * 4 + n % 64 / 16;
    int id = reinterpret_cast<const short*>(table)[group];
    const auto* corrections = reinterpret_cast<const signed char*>(table) + K * N / 64;
    base += 16 * corrections[id * 128 + k % 8 * 16 + n % 16];
#else
    int offset = k * N + n;
#endif
    unsigned h = high[offset];
    unsigned low = (mid[offset] << 4) | ((tail[offset / 2] >> (4 * (n & 1))) & 15);
#if LAYOUT == 0
    unsigned bank = h - (tag & 65535);
    if (bank <= (tag >> 16)) return table[(bank << 12) | low];
#endif
    unsigned exponent = ((h >> 11) & 15) + base;
    return ((h & 32768) << 16) | (exponent << 23) | ((h & 2047) << 12) | low;
}

// Transpose to canonical rows through a padded tile to coalesce both directions.
extern "C" __global__ void cutlass_nf28_decode(
        const unsigned short* high, const Byte* mid, const Byte* tail,
        const unsigned* table, unsigned* out, int K, int N, unsigned base, unsigned tag) {
    __shared__ unsigned tile[64][65];
    int col = threadIdx.x % 64;
    int k0 = blockIdx.x * 64;
    int n0 = blockIdx.y * 64;
    #pragma unroll
    for (int row = threadIdx.x / 64; row < 64; row += 4)
        tile[row][col] = weight(high, mid, tail, table, k0 + row, n0 + col, K, N, base, tag);
    __syncthreads();
    #pragma unroll
    for (int row = threadIdx.x / 64; row < 64; row += 4)
        out[(n0 + row) * K + k0 + col] = tile[col][row];
}

// Small prefill always has eight splits and N is a multiple of 64.
extern "C" __global__ void cutlass_nf28_finish_small(
        const unsigned short* high, const Byte* mid, const Byte* tail,
        const unsigned* table, const float* x, const float* partials,
        const int* flags, const float* bias, float* y,
        int M, int K, int N, unsigned base, unsigned tag) {
    int m = blockIdx.y;
    int n = blockIdx.x * 64 + threadIdx.x;
    int offset = m * N + n;
    int bad = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) bad |= flags[i * M + m];
    float value = 0.f;
    if (bad) {
        // Narrowing any partition was unsafe. Preserve sequential FP32 FMA order.
        #pragma unroll 16
        for (int k = 0; k < K; ++k) {
            unsigned bits = weight(high, mid, tail, table, k, n, K, N, base, tag);
            value = __fmaf_rn(x[m * K + k], __uint_as_float(bits), value);
        }
    } else {
        float p[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = partials[i * M * N + offset];
        // Match the existing 64-column reduction tree exactly.
        value = ((p[0] + p[1]) + (p[4] + p[5])) + ((p[2] + p[3]) + (p[6] + p[7]));
    }
    y[offset] = bias ? value + bias[n] : value;
}
