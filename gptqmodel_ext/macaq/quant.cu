// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;

template <int kind>
__device__ float load(const void* data, Index offset) {
    if (kind == 0) return ((const float*)data)[offset];
    unsigned short bits = ((const unsigned short*)data)[offset];
    if (kind == 2) return __uint_as_float(unsigned(bits) << 16);
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ unsigned bf16(float x) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ unsigned nibble(float x, float inverse) {
    float a = fabsf(x) * inverse;
    int code = (RNE ? a > .25f : a >= .25f) + (a >= .75f)
             + (RNE ? a > 1.25f : a >= 1.25f) + (a >= 1.75f)
             + (RNE ? a > 2.5f : a >= 2.5f) + (a >= 3.5f)
             + (RNE ? a > 5.f : a >= 5.f);
    return code | ((x < 0.f) << 3);
}

// Four adjacent lanes share a group. Positive FP32 bits place NaNs above infinity.
__device__ void pack(float (&values)[8], unsigned char* packed, unsigned char* scales, Index group, bool active) {
    unsigned peak = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (ROUND) values[i] = __uint_as_float(bf16(values[i]) << 16);
        peak = max(peak, __float_as_uint(values[i]) & 0x7fffffffu);
    }
    peak = max(peak, __shfl_xor_sync(0xffffffff, peak, 1));
    peak = max(peak, __shfl_xor_sync(0xffffffff, peak, 2));
#if RNE
    int e = peak ? max(int(peak >> 23) - 129, -127) : -42;
#else
    float log_peak;
    asm("lg2.approx.f32 %0, %1;" : "=f"(log_peak) : "f"(__uint_as_float(peak)));
    int e = peak ? max(-127, min(126, __float2int_rd(log_peak) - 2)) : -69;
#endif
    float inverse = __uint_as_float(unsigned(127 - e) << 23);
    int lane = threadIdx.x & 3;
    unsigned result = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned lo = nibble(values[2 * j], inverse);
        unsigned hi = nibble(values[2 * j + 1], inverse);
        result |= (lo | (hi << 4)) << (j * 8);
    }
#if ROTATE
    // Transpose the four MMA lane fragments to contiguous four-byte stores.
    unsigned alt = __shfl_xor_sync(0xffffffff, result, 1);
    unsigned pair = lane & 1 ? __byte_perm(alt, result, 0x7362) : __byte_perm(result, alt, 0x5140);
    unsigned partner = __shfl_xor_sync(0xffffffff, pair, 2);
    result = lane & 2 ? __byte_perm(partner, pair, 0x7632) : __byte_perm(pair, partner, 0x5410);
    lane = (lane >> 1) | ((lane & 1) << 1);
#endif
    if (active) {
        ((unsigned*)packed)[group * 4 + lane] = result;
        if (!lane) scales[group] = peak >= 0x7f800000u ? 255 : e + 127;
    }
}

extern "C" __global__ void cutlass_macaq_quant(
    const void* x, const void* scale, const void* bh, unsigned char* packed,
    unsigned char* scales, Index stride, Index groups, int width) {
    Index tid = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 3;
#if ROTATE
    // Each warp rotates sixteen 32-value groups using BF16 tensor cores.
    Index base = (tid / 32) * 16;
    int row = (threadIdx.x % 32) / 4;
    __shared__ unsigned short stage[4][16][36];
    auto xs = stage[threadIdx.x / 32];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        Index g = base + i;
        int col = threadIdx.x % 32;
        float val = 0;
        if (g < groups) {
            Index k = (g % width) * 32 + col;
            val = load<TYPE>(x, (g / width) * stride + k);
            if (SCALE >= 0) val *= load<SCALE>(scale, k);
        }
        xs[i][col] = bf16(val);
    }
    __syncwarp();
    float acc[4][4] = {};
    #pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
        unsigned a[4] = {};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int k = kk + (i / 2) * 8 + lane * 2;
            int r = row + (i % 2) * 8;
            a[i] = xs[r][k] | (unsigned(xs[r][k + 1]) << 16);
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            unsigned b[2] = {};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int k = kk + lane * 2 + (j / 2) * 8 + j % 2;
                b[j / 2] |= bf16(load<BH>(bh, k * 32 + n * 8 + row)) << ((j % 2) * 16);
            }
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        float values[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) values[j] = acc[j / 2][2 * half + j % 2];
        Index group = base + row + half * 8;
        pack(values, packed, scales, group, group < groups);
    }
#else
    Index group = tid / 4;
    Index pos = (group / width) * stride + (group % width) * 32 + lane * 8;
    float values[8] = {};
    if (group < groups) {
#if VECTOR
#if TYPE == 0
        using Scalar = float;
#else
        using Scalar = unsigned short;
#endif
        struct __align__(16) Pack { Scalar data[16 / sizeof(Scalar)]; };
        #pragma unroll
        for (int r = 0; r < 8; r += 16 / sizeof(Scalar)) {
            Pack block = *(const Pack*)((const Scalar*)x + pos + r);
            #pragma unroll
            for (int i = 0; i < 16 / sizeof(Scalar); ++i) values[r+i] = load<TYPE>(block.data, i);
        }
#else
        #pragma unroll
        for (int i = 0; i < 8; ++i) values[i] = load<TYPE>(x, pos + i);
#endif
#if SCALE >= 0
        int col = (group % width) * 32 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) values[i] *= load<SCALE>(scale, col + i);
#endif
    }
    pack(values, packed, scales, group, group < groups);
#endif
}
