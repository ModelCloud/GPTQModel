// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;
using Byte = unsigned char;

template<int TYPE>
__device__ float read(const void* data, Index i) {
    if (TYPE == 0) return ((const float*)data)[i];
    unsigned short v = ((const unsigned short*)data)[i];
    if (TYPE == 2) return __uint_as_float(unsigned(v) << 16);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}

__device__ void write(void* out, Index i, float value) {
#if OUTPUT == 0
    ((float*)out)[i] = value;
#else
    unsigned short bits;
#if OUTPUT == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#endif
    ((unsigned short*)out)[i] = bits;
#endif
}

// Packed byte views alias the permuted GGUF storage. The block stride
// includes the original metadata, including when the subview omits it.
__device__ float weight(const Byte* low, const Byte* high, const void* scales,
                        const void* mins, Index n, Index col, Index k) {
#if FORMAT == 1
    int bit = (low[(k / 128 * 18 + (k % 128) / 8) * n + col] >> (k % 8)) & 1;
    return bit ? read<SCALE>(scales, k / 128 * n + col) : -read<SCALE>(scales, k / 128 * n + col);
#elif FORMAT == 2
    int bit = (((const unsigned*)low)[k / 32 * n + col] >> (k % 32)) & 1;
    return bit ? read<SCALE>(scales, k / 128 * n + col) : -read<SCALE>(scales, k / 128 * n + col);
#else
    Index block = k / 256;
    int pos = k % 32;
#if FORMAT == 6
    int group = k % 256 / 128;
    int part = k % 128 / 32;
    unsigned a = low[(block * 210 + group * 64 + (part % 2) * 32 + pos) * n + col];
    unsigned b = high[(block * 210 + group * 32 + pos) * n + col];
    int q = int(((a >> (4 * (part / 2))) & 15) | (((b >> (part * 2)) & 3) << 4)) - 32;
    float w = q * read<SCALE>(scales, k / 16 * n + col);
#else
    constexpr int bytes = FORMAT == 4 ? 144 : 176;
    int part = k % 256 / 32;
    int q = (low[(block * bytes + (part / 2) * 32 + pos) * n + col] >> (4 * (part % 2))) & 15;
#if FORMAT == 5
    q |= ((high[(block * bytes + pos) * n + col] >> part) & 1) << 4;
#endif
    Index index = k / 32 * n + col;
    float w = q * read<SCALE>(scales, index) - read<SCALE>(mins, index);
#endif
#if SCALE == 1
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(w));
    asm("cvt.f32.f16 %0, %1;" : "=f"(w) : "h"(bits));
#endif
    return w;
#endif
}

extern "C" __global__ void cutlass_gguf_bias(
    const float* dot, const void* x, const Byte* low, const Byte* high,
    const void* scales, const void* mins, const void* bias, void* out,
    Index n, Index width) {
    Index row = blockIdx.x;
    Index col = Index(blockIdx.y) * blockDim.x + threadIdx.x;
    Index i = row * n + col;
    float value = 0.f;
    if (col < n) {
#if BIASED
        value = read<OUTPUT>(out, i);
#else
        value = dot[i] + read<BIAS>(bias, col);
        if (isfinite(value)) write(out, i, value);
#endif
    }

    // Cooperate on each exceptional column, including in a partial warp.
    // Ordinary outputs need no extra reads, buffer or host decision.
    unsigned pending = __ballot_sync(0xffffffff, !isfinite(value));
    int lane = threadIdx.x & 31;
    while (pending) {
        __syncwarp();  // In-place output may have been read by a different lane.
        Index target = col - lane + __ffs(pending) - 1;
        double acc = 0.;
        #pragma unroll 4
        for (Index k = lane; k < width; k += 32) {
            double a = read<INPUT>(x, row * width + k);
            acc += a * weight(low, high, scales, mins, n, target, k);
        }
        #pragma unroll
        for (int step = 16; step; step /= 2)
            acc += __shfl_down_sync(0xffffffff, acc, step);
        if (!lane) write(out, row * n + target, float(acc + read<BIAS>(bias, target)));
        pending &= pending - 1;
    }
}
