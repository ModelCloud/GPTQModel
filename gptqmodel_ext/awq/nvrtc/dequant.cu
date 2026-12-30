// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#if SCALE == 0
using Scale = float;
#else
using Scale = unsigned short;
#endif

__device__ float load_scale(Scale x) {
#if SCALE == 0
    return x;
#elif SCALE == 1
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(x));
    return f;
#else
    return __uint_as_float(unsigned(x) << 16);
#endif
}

#if OUTPUT == 0
using Result = float;
#elif OUTPUT == 3
using Result = double;
#else
using Result = unsigned short;
#endif
constexpr int VEC = 16 / sizeof(Result);
struct __align__(16) Pack { Result v[VEC]; };

extern "C" __global__ void cutlass_awq_dequant(
    const unsigned* weights, const Scale* scales, const unsigned* zeros,
    Pack* out, long long count, long long group_packs, long long row_packs) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const long long g = (i / group_packs) * row_packs + i % row_packs;
    const unsigned w = weights[i / (8 / VEC)];
    const unsigned z = zeros[g / (8 / VEC)];
    Pack result;
    #pragma unroll
    for (int j = 0; j < VEC; ++j) {
        // AWQ stores the four even columns before the four odd columns.
        int col = (i % (8 / VEC)) * VEC + j;
        int shift = 4 * ((col >> 1) + 4 * (col & 1));
        int code = int((w >> shift) & 15) - int((z >> shift) & 15);
        float scale = load_scale(scales[g * VEC + j]);
#if OUTPUT == 3
        result.v[j] = double(code) * scale;
#elif OUTPUT == 0
        result.v[j] = code * scale;
#elif OUTPUT == 1
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result.v[j]) : "f"(code * scale));
#else
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result.v[j]) : "f"(code * scale));
#endif
    }
    out[i] = result;
}
