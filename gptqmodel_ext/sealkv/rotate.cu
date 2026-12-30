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

#if OUTPUT == 0
using Output = float;
#else
using Output = unsigned short;
#endif

__device__ Output convert(float v) {
#if OUTPUT == 0
    return v;
#else
    unsigned short bits;
#if OUTPUT == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(v));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(v));
#endif
    return bits;
#endif
}

// A warp handles one row, first across lanes and then across registers.
#if REPLAY
#if VALUE_BITS
// Pass group addresses by value in CUDA parameter space. Graph replay needs
// no host pointer table, device allocation or asynchronous table upload.
struct Record {
    const unsigned char* codes;
    const unsigned char* mean;
    const unsigned short* scale;
    const unsigned short* step;
};
struct ReplayBatch {
    const float* book;
    const float* signs;
    Output* output[2];
    Index rows, tokens, heads, out_tokens, token_offset, group_tokens;
    Record groups[16][2];
};
extern "C" __global__ void cutlass_sealkv_replay_pair(const __grid_constant__ ReplayBatch batch) {
    const auto& record = batch.groups[blockIdx.z][blockIdx.y];
    auto codes = record.codes;
    auto mean = record.mean;
    auto scale = record.scale;
    auto step = record.step;
    auto book = batch.book;
    auto signs = batch.signs;
    auto out = batch.output[blockIdx.y];
    Index rows = batch.rows, tokens = batch.tokens, heads = batch.heads, out_tokens = batch.out_tokens;
    Index token_offset = batch.token_offset + blockIdx.z * batch.group_tokens;
    const int bits = blockIdx.y ? VALUE_BITS : REPLAY;
#else
extern "C" __global__ void cutlass_sealkv_replay(
    const unsigned char* codes, const unsigned char* mean,
    const unsigned short* scale, const unsigned short* step,
    const float* book, const float* signs, Output* out,
    Index rows, Index tokens, Index heads, Index out_tokens, Index token_offset) {
    constexpr int bits = REPLAY;
#endif
#else
extern "C" __global__ void cutlass_sealkv_rotate(
#if SINGLE
    const Scalar* input, const float* signs, Output* out, Index rows) {
    constexpr Index sd = 1;
#else
    const Scalar* keys, const Scalar* values, const float* signs, Output* out,
    Index rows, Index batches, Index heads, Index tokens,
    Index sg, Index sb, Index sh, Index st, Index sd) {
    auto input = blockIdx.y ? values : keys;
#endif
#endif
    Index row = Index(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x % 32;
#if REPLAY
    const int bytes = D * bits / 8;
    Index head = row / tokens;
    Index offset = heads ? (head % heads) * out_tokens + token_offset
        + (head / heads) * tokens + row % tokens : row;
    float r = read(scale[row]), t = read(step[head]);
    codes += row * bytes;
    mean += head * (D / 2);
#else
    Index offset = row * D;
#if STRIDED
    Index b = row / tokens / heads;
    offset = b / batches * sg + b % batches * sb + row / tokens % heads * sh + row % tokens * st;
#endif
#endif
    constexpr int count = (D + 31) / 32;
    float v[count];
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        int col = i * 32 + lane;
#if REPLAY
        v[i] = 0.f;
        if (col < D) {
            int byte = col * bits / 8;
            int shift = col * bits % 8;
            unsigned window = codes[byte] | (codes[(byte + 1) % bytes] << 8);
            if (bits == 3 && shift == 7) window |= codes[(byte + 2) % bytes] << 16;
            int code = (window >> shift) & 1023;
            int level = ((mean[col / 2] >> (4 * (col % 2))) & 15) - 8;
            v[i] = (__fmul_rn(book[code], r) + __fmul_rn(float(level), t)) * signs[col];
        }
#else
        v[i] = col < D ? read(input[offset + col * (STRIDED ? sd : 1)]) : 0.f;
        if (INVERSE && col < D) v[i] *= signs[col];
#endif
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
#if REPLAY
        if (col < D) out[offset * D + col] = convert(v[i] * SCALE);
#else
        if (col < D) out[(row + blockIdx.y * rows) * D + col] = convert(v[i] * SCALE * (INVERSE ? 1.f : signs[col]));
#endif
    }
}
