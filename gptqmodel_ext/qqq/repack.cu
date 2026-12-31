// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

// Each checkpoint word holds four rows from columns c and c+8.
// Undo the two QQQ interleaves from QQQLinear._get_perms().
__device__ __forceinline__ unsigned unpack_four(unsigned word, bool grouped) {
    if (grouped) {
        return (word & 15) | ((word >> 12) & 0xf0)
             | ((word << 4) & 0xf00) | ((word >> 8) & 0xf000);
    }
    return (word & 15) | ((word >> 4) & 0xf0)
         | ((word >> 8) & 0xf00) | ((word >> 12) & 0xf000);
}

extern "C" __global__ void cutlass_qqq_repack(
    const unsigned* checkpoint, unsigned* packed, long long tiles,
    long long row_stride, long long word_stride, int tiles_per_row, int grouped
) {
    // Each warp transposes an 8 x 64 region of one 16 x 64 tile.
    const long long tile = (long long)blockIdx.x * 4 + threadIdx.x / 64;
    if (tile >= tiles) return;
    const long long row = tile <= 0xffffffffLL ? (unsigned)tile / (unsigned)tiles_per_row : tile / tiles_per_row;
    const int half_row = (threadIdx.x >> 5) & 1;
    const int lane = threadIdx.x & 31;
    const long long src = (tile - row * tiles_per_row) * 128 + (lane / 4) * 16 + half_row * 8 + lane % 4;
    const unsigned* pair = checkpoint + row * row_stride + src * word_stride;
    const unsigned a = pair[0], b = pair[4 * word_stride];
    unsigned* dst = packed + tile * 64 + (row + (long long)half_row) * tiles_per_row * 64
                   + (lane % 4) * 16 + lane / 4;
    const int lo = grouped ? 0 : 4;
    const int hi = grouped ? 8 : 0;
    dst[0] = unpack_four(a >> lo, grouped) | (unpack_four(b >> lo, grouped) << 16);
    dst[8] = unpack_four(a >> hi, grouped) | (unpack_four(b >> hi, grouped) << 16);
}
