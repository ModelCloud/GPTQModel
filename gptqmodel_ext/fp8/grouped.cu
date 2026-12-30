// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;
using Byte = unsigned char;
using Half = unsigned short;

template<int Type> __device__ float read(const void* data, Index i) {
    if (Type == 0) return ((const float*)data)[i];
    Half bits = ((const Half*)data)[i];
    if (Type == 2) return __uint_as_float(unsigned(bits) << 16);
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ void write(void* data, Index i, float value) {
#if OUTPUT == 0
    ((float*)data)[i] = value;
#else
    Half bits;
#if OUTPUT == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#endif
    ((Half*)data)[i] = bits;
#endif
}

// Each nibble selects one of the sixteen E4M3 bytes for -8 through +7.
__device__ unsigned pack(unsigned word) {
    unsigned neg = __byte_perm(0xcaccced0, 0xb8c0c4c8, word);
    unsigned pos = __byte_perm(0x44403800, 0x4e4c4a48, word);
    unsigned pick = ((word >> 3) & 1) | ((word << 1) & 0x100) |
                    ((word << 5) & 0x10000) | ((word << 9) & 0x1000000);
    return (pos & (pick * 255)) | (neg & ~(pick * 255));
}

extern "C" __global__ void cutlass_grouped_fp8_gemm(
    const Byte* a, const void* weights, const void* scales, const float* tokens,
    const void* bias, void* out, Index rows, Index n, Index k) {
    int lane = threadIdx.x % 32, r = lane / 4, t = lane % 4;
    // Visit adjacent row tiles first when the unpacked matrix exceeds L2.
    bool reuse = !PACKED && n > 4096 && rows > 16 && gridDim.z == 1 && n <= 65535 * 32;
    Index y = reuse ? blockIdx.x : blockIdx.y;
    Index row = ((Index(blockIdx.z) * 65535 + y) * blockDim.x / 32 + threadIdx.x / 32) * 16;
    Index col = Index(reuse ? blockIdx.y : blockIdx.x) * 32;
    if (row >= rows) return;
    float total[4][4] = {};
    for (Index group = 0; group < k / 128; ++group) {
        float tile[4][4] = {};
        #pragma unroll 2
        for (int step = 0; step < 4; ++step) {
            Index base = group * 128 + step * 32;
            unsigned av[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                Index m = row + r + (l % 2) * 8;
                av[l] = m < rows ? *(const unsigned*)(a + m * k + base + t * 4 + (l / 2) * 16) : 0;
            }
            // Assign four adjacent output columns per row of each MMA
            // fragment. Each lane transposes four E4M3 bytes per load.
            unsigned bv[4][2] = {};
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                Index b = base + t * 4 + l * 16;
                Index c = col + r * 4;
#if PACKED
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned word = c+j < n ? ((const unsigned*)weights)[b / 8 * n + c+j] : 0;
                    bv[j][l] = pack(word >> ((t & 1) * 16));
                }
#else
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const Byte* src = (const Byte*)weights + (b + i) * n;
                    unsigned word = 0;
#if ALIGNED
                    if (c < n) word = *(const unsigned*)(src + c);
#else
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (c + j < n) word |= unsigned(src[c + j]) << (8 * j);
#endif
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        bv[j][l] |= ((word >> (j * 8)) & 255) << (i * 8);
                }
#endif
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(tile[j][0]), "+f"(tile[j][1]), "+f"(tile[j][2]), "+f"(tile[j][3])
                    : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(bv[j][0]), "r"(bv[j][1]));
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                Index c = col + (t * 2 + l % 2) * 4 + j;
                if (c < n) total[j][l] += tile[j][l] * read<SCALE>(scales, group * n + c);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            Index c = col + (t * 2 + l % 2) * 4 + j;
            Index m = row + r + (l / 2) * 8;
            if (m < rows && c < n) {
                float v = total[j][l] * tokens[m];
                if (bias) v += read<BIAS>(bias, c);
                write(out, m * n + c, v);
            }
        }
    }
}
