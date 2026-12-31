// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;
using Byte = unsigned char;
#if TYPE == 0
using Scalar = float;
#else
using Scalar = unsigned short;
#endif

__device__ float load(Scalar x) {
#if TYPE == 0
    return x;
#elif TYPE == 1
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(x));
    return f;
#else
    return __uint_as_float(unsigned(x) << 16);
#endif
}

__device__ unsigned encode(float x) {
    unsigned short pair;
    x = fminf(fmaxf(x, 0x1p-9f), 448.f);
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(pair) : "f"(x));
    return pair & 255;
}

__device__ float decode(unsigned code) {
    unsigned pair;
    float f;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"((unsigned short)code));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short)pair));
    return f;
}

__device__ float sum16(float f) {
    #pragma unroll
    for (int step = 8; step; step >>= 1)
        f += __shfl_xor_sync(0xffffffff, f, step);
    return f;
}

struct Candidate {
    unsigned local, code;
    float value, error;
};

struct Block {
    float x, global, low, high;
    __device__ float normalize(float f) const { return (f * low) * high; }

    __device__ Candidate evaluate(unsigned local) const {
        float scale = decode(local) * global;
        float f = __fdiv_rn(x, scale);
        float a = fabsf(f);
        unsigned magnitude = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f)
                             + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
        unsigned code = magnitude | ((f < 0.f) << 3);
        float value = ((0xc8643210u >> (4 * magnitude)) & 15) * (f < 0.f ? -.5f : .5f);
        float delta = (magnitude ? value * normalize(scale) : 0.f) - normalize(x);
        float error = sum16(delta * delta);
        return {local, code, value, scale > 0.f && isfinite(scale) ? error : __uint_as_float(0x7f800000)};
    }

    __device__ Candidate refine(float v) const {
        float denominator = sum16(v * v);
        float optimal = __fdiv_rn(sum16(normalize(x) * v), fmaxf(denominator, 1.f));
        return evaluate(encode(denominator > 0.f ? __fdiv_rn(optimal, normalize(global)) : 1.f));
    }
};

// A half warp searches one 16-element block. Normalize errors by a shared
// power of two before comparing scales, including for subnormal inputs.
extern "C" __global__ void cutlass_nvfp4_pack(
    const Scalar* x, const float* global, Byte* packed, Byte* scales, Index rows, Index width, Index padded,
    Index row_stride, Index col_stride) {
    Index row = Index(blockIdx.z) * 65535 + blockIdx.y;
    if (row >= padded) return;
    Index group = blockIdx.x;
    int element = threadIdx.x;
    int block = element / 16;
    Index offset = group * padded * 8 + (row / 128) * 1024 + (block / 4) * 512
                   + (row % 32) * 16 + ((row % 128) / 32) * 4 + block % 4;
    if (row >= rows) {
        if (!(element % 16)) scales[offset] = 0;
        return;
    }
    Index index = row * width + group * 128 + element;
    float value = load(x[row * row_stride + (group * 128 + element) * col_stride]);
    unsigned peak = __float_as_uint(value) & 0x7fffffff;
    #pragma unroll
    for (int step = 8; step; step >>= 1)
        peak = max(peak, __shfl_xor_sync(0xffffffff, peak, step));
    float maximum = __uint_as_float(peak);
    int exponent = peak >= 0x800000 ? int(peak >> 23) - 126 : (peak ? -117 - __clz(peak) : 0);
    int low = min(max(-exponent, -126), 126);
    Block b{value, *global, __int_as_float((low + 127) << 23), __int_as_float((127 - exponent - low) << 23)};
    Candidate six = b.evaluate(encode(peak ? __fdiv_rn(maximum, 6.f * b.global) : 1.f));
    Candidate best = six;
#if RECIPE >= 1
    Candidate four = b.evaluate(encode(peak ? __fdiv_rn(maximum, 4.f * b.global) : 1.f));
    if (four.error <= best.error) best = four;
#endif
#if RECIPE >= 2
    Candidate a = b.refine(four.value);
    Candidate c = b.refine(six.value);
    if (a.error < best.error) best = a;
    if (c.error < best.error) best = c;
    Candidate d = b.refine(best.value);
    if (d.error < best.error) best = d;
#endif
#if RECIPE == 3
    int center = best.local;
    #pragma unroll 4
    for (int i = -8; i <= 8; ++i) {
        Candidate candidate = b.evaluate(min(max(center + i, 1), 126));
        if (candidate.error < best.error) best = candidate;
    }
#endif
    unsigned second = __shfl_xor_sync(0xffffffff, best.code, 1);
    if (!(element % 2)) packed[index / 2] = best.code | (second << 4);
    if (!(element % 16)) scales[offset] = isfinite(maximum) ? best.local : 127;
}
