// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

extern "C" __global__ void cutlass_w4a_unpack(
    const unsigned* packed, unsigned char* out, long long columns,
    long long ps, long long pc, long long os, long long oc) {
    long long word = blockIdx.x;
    long long col = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= columns) return;
    unsigned bits = packed[word * ps + col * pc];
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float lo = float((bits >> (4 * i)) & 15) - 8.f;
        float hi = float((bits >> (4 * i + 4)) & 15) - 8.f;
        unsigned short pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(hi), "f"(lo));
        out[(word * 8 + i) * os + col * oc] = pair;
        out[(word * 8 + i + 1) * os + col * oc] = pair >> 8;
    }
}
