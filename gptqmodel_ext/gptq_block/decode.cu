// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

// Each group of 32 codes spans three consecutive words. Only lanes 10
// and 21 cross word boundaries. Never read a fourth word at the tail.
__device__ unsigned unpack(const unsigned* p, int lane, int stride) {
    unsigned shift = 3 * lane;
    p += (shift / 32) * stride;
    shift %= 32;
    unsigned code = *p >> shift;
    if (shift > 29) code |= p[stride] << (32 - shift);
    return code & 7;
}

extern "C" __global__ void cutlass_gptq_decode(
    const unsigned* weights, const unsigned* zeros, const void* scales,
    const int* groups, void* out, int rows, int cols, int num_groups, int start, int width) {
    unsigned offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= width) return;
    unsigned col = start + offset;
    constexpr int lanes = BITS == 3 ? 32 : 32 / BITS;
    constexpr int mask = (1 << BITS) - 1;
    for (int base = blockIdx.y * lanes; base < rows; base += gridDim.y * lanes) {
#if BITS == 3
        const unsigned* p = weights + (base / 32 * 3) * cols + col;
        unsigned a = p[0], b = p[cols], c = p[2 * cols];
#else
        unsigned word = weights[base / lanes * cols + col];
#endif
        #pragma unroll
        for (int lane = 0; lane < lanes; ++lane) {
            int row = base + lane;
            int group = groups[row];
            if (group < 0) group += num_groups;
            if (unsigned(group) >= unsigned(num_groups)) group = 0;  // Bounds validated at load.
#if BITS == 3
            unsigned lo = lane < 11 ? a : (lane < 22 ? b : c);
            unsigned hi = lane < 11 ? b : c;
            int w = __funnelshift_r(lo, hi, lane * 3) & 7;
            int z = !zeros ? 4 : unpack(zeros + (group * (cols / 32) + col / 32) * 3, col % 32, 1);
#else
            int w = (word >> (lane * BITS)) & mask;
            int z = !zeros ? (1 << (BITS - 1)) : (zeros[group * (cols / lanes) + col / lanes] >> ((col % lanes) * BITS)) & mask;
#endif
            int i = group * cols + col;
#if SCALE == 0
            float s = ((const float*)scales)[i];
#elif SCALE == 1
            float s;
            asm("cvt.f32.f16 %0, %1;" : "=f"(s) : "h"(((const unsigned short*)scales)[i]));
#else
            float s = __uint_as_float(unsigned(((const unsigned short*)scales)[i]) << 16);
#endif
            float value = (w - z) * s;
            int dst = row * width + offset;
#if OUTPUT == 0
            ((float*)out)[dst] = value;
#else
            unsigned short bits;
#if OUTPUT == 1
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#else
            asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#endif
            ((unsigned short*)out)[dst] = bits;
#endif
        }
    }
}
