// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

template<int dtype>
struct Element { using type = unsigned short; };
template<> struct Element<0> { using type = float; };
template<int dtype> using Scalar = typename Element<dtype>::type;

template<int dtype>
__device__ float load(Scalar<dtype> x) {
    if constexpr (dtype == 0) return x;
    else if constexpr (dtype == 2) return __uint_as_float(unsigned(x) << 16);
    else {
        float v;
        asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(x));
        return v;
    }
}

template<int dtype>
__device__ Scalar<dtype> cast(float x) {
    if constexpr (dtype == 0) return x;
    else {
        unsigned short v;
        if constexpr (dtype == 2) asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(v) : "f"(x));
        else asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(x));
        return v;
    }
}

template<int dtype, int align>
struct __align__(align) Word { Scalar<dtype> values[8]; };

// Each warp handles 256 columns. Reuse its scale and zero-point across rows.
extern "C" __global__ void cutlass_paro_dequant(
    const unsigned* weight, const Word<SCALE, ALIGN>* scales, const unsigned* zeros,
    Word<OUT, 16>* result, int width, int start, int tile, int rows, int group) {
    const int col = blockIdx.x * 32 + threadIdx.x % 32;
    const long long row_block = blockIdx.y + (long long)blockIdx.z * gridDim.y;
    const long long first = (row_block * 4 + threadIdx.x / 32) * ROWS;
    if (col >= tile || first >= rows) return;
    const int word = start + col;
    const long long meta = (first / group) * width + word;
    // Apply lazy negation to whole unsigned words before unpacking, including INT_MIN.
    const unsigned z = NEG_ZEROS ? -zeros[meta] : zeros[meta];
    const auto s = scales[meta];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (first + r >= rows) break;
        const unsigned raw = weight[(first + r) * width + word];
        const unsigned w = NEG_WEIGHT ? -raw : raw;
        Word<OUT, 16> decoded;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            // AWQ stores even columns in the low half and odd columns in the high half.
            const int shift = (i >> 1) * 4 + (i & 1) * 16;
            int diff = int((w >> shift) & 15) - int((z >> shift) & 15);
            const float scale = load<SCALE>(s.values[i]);
            float value = diff * (NEG_SCALES ? -scale : scale);
            // FP16 scales round the product in half. BF16 scales promote to FP32.
            if constexpr (SCALE == 1 && OUT != 1) value = load<1>(cast<1>(value));
            decoded.values[i] = cast<OUT>(value);
        }
        result[(first + r) * tile + col] = decoded;
    }
}
