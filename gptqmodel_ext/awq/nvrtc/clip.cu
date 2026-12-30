// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#if TYPE == 0
using Scalar = float;
#else
using Scalar = unsigned short;
#endif

__device__ float value(Scalar bits) {
#if TYPE == 0
    return bits;
#elif TYPE == 1
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
#else
    return __uint_as_float(unsigned(bits) << 16);
#endif
}

struct __align__(VEC * sizeof(Scalar)) Pack { Scalar v[VEC]; };

extern "C" __global__ void cutlass_awq_clip_kernel(
    Pack* weight, const Scalar* bounds, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Pack p = weight[i];
    Scalar raw = bounds[i / (WIDTH / VEC)];
    float bound = value(raw);
#if TYPE == 0
    Scalar lower = -raw;
#else
    Scalar lower = raw ^ 0x8000;
#endif
    #pragma unroll
    for (int j = 0; j < VEC; ++j) {
        float x = value(p.v[j]);
        if (isnan(bound) || x > bound) p.v[j] = raw;
        else if (x < -bound) p.v[j] = lower;
    }
    weight[i] = p;
}
