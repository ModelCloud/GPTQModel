// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#if TYPE == 0
using Scalar = float;
#else
using Scalar = unsigned short;
#endif

__device__ Scalar narrow(float x) {
#if TYPE == 0
    return x;
#else
    Scalar bits;
#if TYPE == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(x));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(x));
#endif
    return bits;
#endif
}

// A thread expands one or two bytes. Both halves share the same E8M0 scale.
extern "C" __global__ void cutlass_macaq_dequant(
    const unsigned char* packed, const unsigned char* scales, Scalar* out, long long bytes) {
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * VEC;
    if (i >= bytes) return;
    unsigned e = scales[i / 16];
    unsigned raw = VEC == 2 ? *(const unsigned short*)(packed + i) : packed[i];
    // E8M0 zero encodes a subnormal FP32 power of two. 255 denotes NaN.
    float scale = __uint_as_float(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23);
    struct __align__(sizeof(Scalar) * VEC * 2) Result { Scalar values[VEC * 2]; };
    Result result;
    #pragma unroll
    for (int j = 0; j < VEC * 2; ++j) {
        unsigned code = raw >> (4 * j);
        // Twice the eight positive E2M1 magnitudes, packed low nibble first.
        float mag = ((0xc8643210u >> ((code & 7) * 4)) & 15) * 0.5f;
        result.values[j] = narrow((code & 8 ? -mag : mag) * scale);
    }
    *(Result*)(out + i * 2) = result;
}
