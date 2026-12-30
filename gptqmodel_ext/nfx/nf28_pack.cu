// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Byte = unsigned char;
using Index = long long;

// One CTA per 64x64 tile. Each thread owns one canonical 8-value group.
// Scan and write must agree on the count and ordering of 8x16 corrections.
extern "C" __global__ void cutlass_nf28_pack(
        const Byte* p, const unsigned* escapes, int* counts, Byte* status, const int* prefix,
        unsigned short* high, Byte* mid, Byte* tail, short* ids, signed char* corrections,
        Index row, Index byte, Index erow, Index ecol, Index entries,
        int n, int base, int first_tile, int first_id) {
    int t = threadIdx.x;
    int local = blockIdx.x;
    int tile = first_tile + local;
    int k0 = tile / (n / 64) * 56;
    int n0 = tile % (n / 64) * 64;
    int group = t / 64, col = t % 64;

    // Transpose coalesced input through shared memory. Odd pitch avoids
    // bank conflicts when reading one word per output column.
    __shared__ unsigned packed[64][57];
    __shared__ unsigned mask;
    if (!t) mask = 0;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        int i = t + j * 512;
        int r = i / 56, w = i % 56;
        const Byte* src = p + (n0 + r) * row + Index(k0 + w) * 4 * byte;
#if ALIGNED
        packed[r][w] = *reinterpret_cast<const unsigned*>(src);
#else
        packed[r][w] = src[0] | (unsigned(src[byte]) << 8) |
                       (unsigned(src[2 * byte]) << 16) | (unsigned(src[3 * byte]) << 24);
#endif
    }
    __syncthreads();
    const unsigned* words = packed[col] + group * 7;
    unsigned long long head = words[0] | (static_cast<unsigned long long>(words[1]) << 32);
    bool escape = (head & 0xffffffffffULL) == 0;
    unsigned index = (words[1] >> 8) | (words[2] << 24);
    bool invalid = escape && index >= entries;
    bool standard = false, doubled = false, flagged = false;
    int corr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bit = 40 + 23 * i;
        int w = bit / 32;
        unsigned mantissa = __funnelshift_r(words[w], words[w == 6 ? 6 : w + 1], bit % 32);
        unsigned meta = __brev(unsigned(head >> (5 * i))) >> 27;
        unsigned bits = ((meta >> 4) << 31) | ((2 * base + (meta & 15)) << 23) | (__brev(mantissa) >> 9);
        if (escape) bits = invalid ? 0 : escapes[index * erow + i * ecol];
        int delta = int((bits >> 23) & 255) - 2 * base;
        corr[i] = delta >> 4;
        flagged |= corr[i] != 0;
#if WRITE
        int offset = local * 4096 + (group * 8 + i) * 64 + col;
        high[offset] = ((bits >> 16) & 32768) | ((delta & 15) << 11) | ((bits >> 12) & 2047);
        mid[offset] = bits >> 4;
        unsigned odd = __shfl_xor_sync(0xffffffff, bits, 1);
        if (!(col & 1)) tail[offset / 2] = (bits & 15) | (odd << 4);
#else
        unsigned mag = bits & 0x7fffffff;
        standard |= mag && (mag < (101 << 23) || mag > 0x41700000);
        doubled |= mag && (mag < (100 << 23) || mag > 0x40f00000);
#endif
    }
    int micro = t / 16;
    if (flagged) atomicOr(&mask, 1u << micro);
    __syncthreads();
#if WRITE
    int prior = tile ? prefix[tile - 1] : 0;
    int id = prior + __popc(mask & ((1u << micro) - 1)) + 1;
    bool active = mask & (1u << micro);
    if (!(t & 15)) ids[local * 32 + micro] = active ? id : 0;
    if (active) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            corrections[(id - first_id) * 128 + i * 16 + col % 16] = corr[i];
    }
#else
    int unsafe = __syncthreads_or(standard);
    int unsafe2 = __syncthreads_or(doubled);
    int bad = __syncthreads_or(invalid);
    if (!t) {
        counts[tile] = __popc(mask);
        status[tile] = unsafe;
        status[gridDim.x + tile] = unsafe2;
        status[2 * gridDim.x + tile] = bad;
    }
#endif
}
