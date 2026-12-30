// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

// PHASE 0 runs value-only replay, 1 saves per-group training parameters,
// 2 and 3 emit the multiply and division partials for Torch reductions.
extern "C" __global__ void cutlass_paro_ste(
    const float* weight, const float* scales, const float* zeros, float* out,
    float* saved_scale, float* saved_zero, const float* grad, float* partial,
    long long count, long long size, float lower, float upper) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long i = tid * VEC;
    if (i >= count) return;
    long long group = i / GROUP;
    float scale = scales[group];
    float zero = AFFINE ? zeros[group] : 0.f;
#if PHASE < 2
    scale = fminf(fmaxf(scale, 1e-5f), 1e5f);
    if (AFFINE) zero = fminf(fmaxf(rintf(-zero), lower), upper);
#if PHASE == 1
    // Write consecutive parameters from the first count / GROUP lanes.
    if (tid < count / GROUP) {
        saved_scale[tid] = fminf(fmaxf(scales[tid], 1e-5f), 1e5f);
        if (AFFINE) saved_zero[tid] = fminf(fmaxf(rintf(-zeros[tid]), lower), upper);
    }
#endif
#endif
    struct __align__(4 * VEC) Pack { float v[VEC]; };
    Pack w = *(const Pack*)(weight + i);
    Pack result;
    #pragma unroll
    for (int j = 0; j < VEC; ++j) {
        float scaled = __fdiv_rn(w.v[j], scale);
#if PHASE == 3
        partial[i] = (grad[i] * scale) * __fdiv_rn(-scaled, scale);
#else
        float rounded = rintf(scaled);
        if (AFFINE) rounded += zero;
        float quant = fminf(fmaxf(rounded, lower), upper);
        if (AFFINE) quant -= zero;
#if PHASE == 2
        out[i] = __fdiv_rn(grad[i] * scale, scale);
        partial[i] = grad[i] * quant;
#else
        result.v[j] = quant * scale;
#endif
#endif
    }
#if PHASE < 2
    *(Pack*)(out + i) = result;
#endif
}
