// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;

__device__ float load_bias(const void* bias, Index i) {
#if BIAS == 0
    return ((const float*)bias)[i];
#elif BIAS == 1
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(((const unsigned short*)bias)[i]));
    return value;
#elif BIAS == 2
    return __uint_as_float(unsigned(((const unsigned short*)bias)[i]) << 16);
#else
    return 0.f;
#endif
}

extern "C" __global__ void cutlass_ftq_reduce(
    const float* partials, const void* bias, const int* plan, void* output,
    Index tokens, int columns, int experts, int splits) {
    Index task = blockIdx.z;
    Index start = plan ? plan[task * 3 + 1] : task * gridDim.y;
    Index end = plan ? plan[task * 3 + 2] : tokens;
    Index expert = plan ? plan[task * 3] : 0;
    unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    Index row = start + blockIdx.y;
    if (column >= columns || row >= end) return;
    Index element = row * columns + column;
    float values[1 + GATED];
    #pragma unroll
    for (int bank = 0; bank <= GATED; ++bank) {
        Index plane = tokens * columns;
        float total = partials[bank * splits * plane + element];
        for (int i = 1; i < splits; ++i)
            total += partials[(bank * splits + i) * plane + element];
        values[bank] = total + load_bias(bias, (bank * experts + expert) * columns + column);
    }
    float value = values[0];
#if GATED
    value = __fdividef(value, 1.f + __expf(-value)) * values[1];
#endif
#if OUTPUT == 0
    ((float*)output)[element] = value;
#else
    unsigned short bits;
#if OUTPUT == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
#endif
    ((unsigned short*)output)[element] = bits;
#endif
}
