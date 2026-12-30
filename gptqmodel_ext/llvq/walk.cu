// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using I = long long;

// One thread ranks or reconstructs all 24 coordinates of a shell point.
extern "C" __global__ void cutlass_llvq_walk(
    const void* input, const I* cosets, const I* order, const I* groups,
    const I* offsets, const I* counts, const int* buckets, void* output, I n) {
    I lane = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane >= n) return;
#if ENCODE
    int coset = cosets[lane];
    I rank = offsets[coset];
#else
    I shape = ((const I*)input)[lane] & ((1LL << 47) - 1);
    int coset = buckets[shape >> SHIFT];
    I start = offsets[coset];
    #pragma unroll
    for (int step = 2; step; step >>= 1) {
        if (coset + step < 8192 && offsets[coset + step] <= shape) {
            coset += step;
            start = offsets[coset];
        }
    }
    I rank = shape - start;
#endif
    int group = groups[coset], parity = coset >> 12, remaining = 192;
    int wi = group % 5;
    int ones = wi == 0 ? 0 : wi == 4 ? 24 : 4 + wi * 4;
    #pragma unroll 4
    for (int i = 0; i < 24; ++i) {
        int coord = order[(coset % 4096) * 24 + i];
        int residue = (coset >> 12) + 2 * (i < ones);
        int first = -13 + ((residue + 13) & 3);
        int base = (((group * 24 + i) * 193 + remaining) * 2 + parity) * 7;
#if ENCODE
        int x = ((const float*)input)[lane * 24 + coord];
        int j = (x - first) / 4;
        if (j > 0) rank += counts[base + j - 1];
#else
        // Search cumulative counts in three comparisons without reloading the offset.
        int j = 0;
        I offset = 0;
        #pragma unroll
        for (int step = 4; step; step >>= 1) {
            int probe = j + step;
            I count = counts[base + probe - 1];
            if (rank >= count) {
                j = probe;
                offset = count;
            }
        }
        int x = first + j * 4;
        ((float*)output)[lane * 24 + coord] = x;
        rank -= offset;
#endif
        parity ^= ((x - residue) >> 2) & 1;
        remaining -= x * x;
    }
#if ENCODE
    ((I*)output)[lane] = rank;
#endif
}
