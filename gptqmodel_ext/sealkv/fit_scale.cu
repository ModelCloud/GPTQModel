// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;
constexpr int row_bytes = D * B / 8;

// A wrapping ten-bit code may span three bytes at a seven-bit shift.
__device__ float lookup(const unsigned char* codes, const float* book, int col) {
    int byte = col * B / 8, shift = col * B % 8;
    unsigned window = codes[byte] | (codes[(byte + 1) % row_bytes] << 8);
    if (B == 3 && shift == 7) window |= codes[(byte + 2) % row_bytes] << 16;
    return book[(window >> shift) & 1023];
}

struct FitArgs {
    const float* normalized;
    const unsigned char* codes;
    const float* book;
    unsigned short* scales;
    Index row_base, rows;
};

extern "C" __global__ void cutlass_sealkv_fit_scale(FitArgs args) {
    auto normalized = args.normalized;
    auto codes = args.codes;
    auto book = args.book;
    auto scales = args.scales;
    Index row_base = args.row_base, rows = args.rows;
    Index row = Index(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x % 32;
    normalized += row * D;
    codes += (row + row_base) * row_bytes;
    constexpr int elements = D == 256 ? 2 : 1;
    constexpr int groups = D <= 32 ? 1 : D / (32 * elements);
    constexpr int active = D < 32 ? D : 32;
    float nums[groups], dens[groups];
    // Preserve the original FP32 butterfly order, including the first FMA.
    #pragma unroll
    for (int g = 0; g < groups; ++g) {
        int col = (g * 32 + lane) * elements;
        float v = col < D ? lookup(codes, book, col) : 0.f;
        float n = col < D ? normalized[col] : 0.f;
        float num, den;
        if (elements == 2) {
            float w = lookup(codes, book, col + 1);
            num = __fmaf_rn(n, v, __fmul_rn(normalized[col + 1], w));
            den = __fmaf_rn(v, v, __fmul_rn(w, w));
        } else {
            num = __fmaf_rn(n, v, __shfl_xor_sync(0xffffffff, n * v, active / 2));
            den = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffff, v * v, active / 2));
        }
        #pragma unroll
        for (int i = elements == 2 ? 16 : active / 4; i; i >>= 1) {
            num += __shfl_xor_sync(0xffffffff, num, i);
            den += __shfl_xor_sync(0xffffffff, den, i);
        }
        nums[g] = num;
        dens[g] = den;
    }
    #pragma unroll
    for (int stride = groups / 2; stride; stride >>= 1) {
        #pragma unroll
        for (int g = 0; g < stride; ++g) {
            nums[g] += nums[g + stride];
            dens[g] += dens[g + stride];
        }
    }
    if (!lane) {
        float scale = __uint_as_float(unsigned(scales[row + row_base]) << 16);
        if (dens[0] > 0.f)
            asm("div.full.f32 %0, %1, %2;" : "=f"(scale) : "f"(scale * nums[0]), "f"(fmaxf(dens[0], 1e-30f)));
        unsigned short result;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(fmaxf(scale, 0.f)));
        scales[row + row_base] = result;
    }
}
