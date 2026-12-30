// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#if TYPE == 0
extern "C" __global__ void cutlass_bnb_absmax(
    const unsigned char* packed, const float* table, const float* nested,
    const float* offset, float* out, long long count) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        // Separate rounding matches Torch's multiply followed by add.
        out[i] = __fmul_rn(table[packed[i]], nested[i / BS]) + *offset;
    }
}
#else
#if TYPE == 1
using Scalar = float;
__device__ Scalar convert(float f) { return f; }
#else
using Scalar = unsigned short;
__device__ Scalar convert(float f) {
    Scalar s;
#if TYPE == 2
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(s) : "f"(f));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(s) : "f"(f));
#endif
    return s;
}
#endif

struct __align__(4 * sizeof(Scalar)) Group { Scalar v[4]; };

extern "C" __global__ void cutlass_bnb_decode(
    const unsigned char* packed, const float* table, const float* scales,
    Scalar* out, long long count) {
    // Packed nibbles run across row boundaries, including odd K.
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= count) return;
    float scale = scales[i / BS];
    if (i + 4 <= count) {
        unsigned a = packed[i / 2], b = packed[i / 2 + 1];
        Group decoded = {convert(table[a >> 4] * scale), convert(table[a & 15] * scale),
                         convert(table[b >> 4] * scale), convert(table[b & 15] * scale)};
        *(Group*)(out + i) = decoded;
    } else {
        for (; i < count; ++i) {
            unsigned byte = packed[i / 2];
            out[i] = convert(table[(i & 1) ? byte & 15 : byte >> 4] * scale);
        }
    }
}
#endif
