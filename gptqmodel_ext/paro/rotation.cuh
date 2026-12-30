// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
// SPDX-License-Identifier: Apache-2.0

/******************************************************************************
 * Adapted from https://github.com/z-lab/paroquant
 ******************************************************************************/

#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
// ROCm/HIP toolchain. Torch hipifies the rotation.cu translation unit but
// leaves this shared header in its CUDA spelling, so map the CUDA-only
// includes and the CUDA bfloat16 spellings onto their HIP equivalents here.
//
// HIP has no <cuda.h> (the CUDA driver API header): this file only needs
// cudaStream_t / cudaGetErrorString, which <hip/hip_runtime.h> provides.
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;

// HIP only exposes the __float22bfloat162_rn(float2) spelling; CUDA also has
// the two-float __floats2bfloat162_rn used below.
static __device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
  return __halves2bfloat162(__float2bfloat16(lo), __float2bfloat16(hi));
}
#else
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

template <typename scalar_t> struct RotateAccess;

template <> struct RotateAccess<float> {
  __device__ static float to_float(float v) { return v; }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE, bool USE_SCALE>
  __device__ static void load_group(float *__restrict__ x_grp, const float *__restrict__ x,
                                    const float *__restrict__ scales, const int64_t s,
                                    const int64_t h,
                                    const int64_t row_base, const int g, const int t) {
    const int base0 = g * GROUP_SIZE + t;
    const int base1 = base0 + GROUP_SIZE / 2;
    float scale0 = USE_SCALE ? scales[base0] : float(1);
    float scale1 = USE_SCALE ? scales[base1] : float(1);
#pragma unroll
    for (int i = 0; i < CTA_M; i++) {
      const int64_t row = row_base + i;
      if (row < s) {
        x_grp[t * ROW_STRIDE + i] = x[row * h + base0] * scale0;
        x_grp[(t + GROUP_SIZE / 2) * ROW_STRIDE + i] = x[row * h + base1] * scale1;
      }
    }
  }

  template <int KROT, int GROUP_SIZE>
  __device__ static void
  load_coeffs(float reg_theta[KROT], int reg_idx[KROT], const int16_t *__restrict__ idx_ij,
              const float *__restrict__ theta, const int64_t h, const int g, const int t) {
#pragma unroll
    for (int r = 0; r < KROT; r++) {
      reg_theta[r] = theta[r * h / 2 + g * GROUP_SIZE / 2 + t];
      reg_idx[r] = *reinterpret_cast<const int *>(idx_ij + r * h + g * GROUP_SIZE + 2 * t);
    }
  }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE>
  __device__ static void apply_one(float *__restrict__ x_grp, const int ij, const float theta) {
    // Pair values come from the checkpoint. Mask them into the group so a
    // crafted (or corrupt) pair cannot index shared memory out of bounds;
    // load-time validation rejects such checkpoints, this is the last guard.
    const uint16_t i = static_cast<uint16_t>(ij & 0xFFFF) % GROUP_SIZE;
    const uint16_t j = static_cast<uint16_t>((ij >> 16) & 0xFFFF) % GROUP_SIZE;
    float s_, c_;
    __sincosf(theta, &s_, &c_);
#pragma unroll
    for (int m = 0; m < CTA_M; m++) {
      float xi = x_grp[i * ROW_STRIDE + m];
      float xj = x_grp[j * ROW_STRIDE + m];
      x_grp[i * ROW_STRIDE + m] = xi * c_ + xj * s_;
      x_grp[j * ROW_STRIDE + m] = xi * (-s_) + xj * c_;
    }
  }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE>
  __device__ static void store_group(float *__restrict__ out, const float *__restrict__ x_grp,
                                     const int64_t s, const int64_t h, const int64_t row_base,
                                     const int g,
                                     const int t) {
    const int base0 = g * GROUP_SIZE + t;
    const int base1 = base0 + GROUP_SIZE / 2;
#pragma unroll
    for (int i = 0; i < CTA_M; i++) {
      const int64_t row = row_base + i;
      if (row < s) {
        out[row * h + base0] = x_grp[t * ROW_STRIDE + i];
        out[row * h + base1] = x_grp[(t + GROUP_SIZE / 2) * ROW_STRIDE + i];
      }
    }
  }
};

template <typename HalfT, typename Half2T, typename Traits> struct RotateAccessHalf {
  __device__ static float to_float(HalfT v) { return Traits::to_float(v); }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE, bool USE_SCALE>
  __device__ static void load_group(HalfT *__restrict__ x_grp, const HalfT *__restrict__ x,
                                    const HalfT *__restrict__ scales, const int64_t s,
                                    const int64_t h,
                                    const int64_t row_base, const int g, const int t) {
    static_assert((ROW_STRIDE % 2) == 0, "ROW_STRIDE must be even for vectorized half access");
    const int offset = GROUP_SIZE * g + 2 * t;
    HalfT scale_i, scale_j;
    if constexpr (USE_SCALE) {
      Half2T scale_pair = *reinterpret_cast<const Half2T *>(scales + offset);
      scale_i = Traits::low(scale_pair);
      scale_j = Traits::high(scale_pair);
    } else {
      scale_i = Traits::from_float(1.0f);
      scale_j = Traits::from_float(1.0f);
    }

#pragma unroll
    for (int i = 0; i < CTA_M; i++) {
      const int64_t row = row_base + i;
      if (row < s) {
        Half2T x2 = *reinterpret_cast<const Half2T *>(x + row * h + offset);
        HalfT lo = Traits::hmul(Traits::low(x2), scale_i);
        HalfT hi = Traits::hmul(Traits::high(x2), scale_j);
        x_grp[(2 * t) * ROW_STRIDE + i] = lo;
        x_grp[(2 * t + 1) * ROW_STRIDE + i] = hi;
      }
    }
  }

  template <int KROT, int GROUP_SIZE>
  __device__ static void
  load_coeffs(float reg_theta[KROT], int reg_idx[KROT], const int16_t *__restrict__ idx_ij,
              const HalfT *__restrict__ theta, const int64_t h, const int g, const int t) {
#pragma unroll
    for (int r = 0; r < KROT; r++) {
      reg_theta[r] = Traits::to_float(theta[r * h / 2 + g * GROUP_SIZE / 2 + t]);
      reg_idx[r] = *reinterpret_cast<const int *>(idx_ij + r * h + g * GROUP_SIZE + 2 * t);
    }
  }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE>
  __device__ static void apply_one(HalfT *__restrict__ x_grp, const int ij, const float theta) {
    static_assert((ROW_STRIDE % 2) == 0, "ROW_STRIDE must be even for vectorized half access");
    const uint16_t i = static_cast<uint16_t>(ij & 0xFFFF) % GROUP_SIZE;
    const uint16_t j = static_cast<uint16_t>((ij >> 16) & 0xFFFF) % GROUP_SIZE;
    float s_, c_;
    __sincosf(theta, &s_, &c_);

#pragma unroll
    for (int m = 0; m < CTA_M / 2; ++m) {
      Half2T *pi2 = reinterpret_cast<Half2T *>(x_grp + i * ROW_STRIDE + m * 2);
      Half2T *pj2 = reinterpret_cast<Half2T *>(x_grp + j * ROW_STRIDE + m * 2);

      float2 xi = Traits::to_float2(*pi2);
      float2 xj = Traits::to_float2(*pj2);

      float2 yi, yj;
      yi.x = fmaf(c_, xi.x, s_ * xj.x);
      yi.y = fmaf(c_, xi.y, s_ * xj.y);
      yj.x = fmaf(c_, xj.x, -s_ * xi.x);
      yj.y = fmaf(c_, xj.y, -s_ * xi.y);

      *pi2 = Traits::from_floats(yi.x, yi.y);
      *pj2 = Traits::from_floats(yj.x, yj.y);
    }
  }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE>
  __device__ static void store_group(HalfT *__restrict__ out, const HalfT *__restrict__ x_grp,
                                     const int64_t s, const int64_t h, const int64_t row_base,
                                     const int g,
                                     const int t) {
    static_assert((ROW_STRIDE % 2) == 0, "ROW_STRIDE must be even for vectorized half access");
    const int base = GROUP_SIZE * g + 2 * t;
#pragma unroll
    for (int i = 0; i < CTA_M; i++) {
      const int64_t row = row_base + i;
      if (row < s) {
        Half2T out2;
        out2.x = x_grp[(2 * t) * ROW_STRIDE + i];
        out2.y = x_grp[(2 * t + 1) * ROW_STRIDE + i];
        *reinterpret_cast<Half2T *>(out + row * h + base) = out2;
      }
    }
  }
};

struct HalfTraits {
  using pair_t = __half2;
  __device__ static float2 to_float2(__half2 v) { return __half22float2(v); }
  __device__ static __half2 from_floats(float a, float b) { return __floats2half2_rn(a, b); }
  __device__ static float to_float(__half v) { return __half2float(v); }
  __device__ static __half from_float(float v) { return __float2half_rn(v); }
  __device__ static __half low(__half2 v) { return __low2half(v); }
  __device__ static __half high(__half2 v) { return __high2half(v); }
  __device__ static __half hmul(__half a, __half b) { return __hmul(a, b); }
};

template <> struct RotateAccess<__half> : RotateAccessHalf<__half, __half2, HalfTraits> {};

struct BFloat16Traits {
  using pair_t = __nv_bfloat162;
  __device__ static float2 to_float2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
  __device__ static __nv_bfloat162 from_floats(float a, float b) {
    return __floats2bfloat162_rn(a, b);
  }
  __device__ static __half2 to_half2(__nv_bfloat162 v) {
    float2 pair = __bfloat1622float2(v);
    return __floats2half2_rn(pair.x, pair.y);
  }
  __device__ static __nv_bfloat162 from_half2(__half2 v) {
    float2 pair = __half22float2(v);
    return __floats2bfloat162_rn(pair.x, pair.y);
  }
  __device__ static float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
  __device__ static __nv_bfloat16 from_float(float v) { return __float2bfloat16(v); }
  __device__ static __nv_bfloat16 low(__nv_bfloat162 v) { return __low2bfloat16(v); }
  __device__ static __nv_bfloat16 high(__nv_bfloat162 v) { return __high2bfloat16(v); }
  __device__ static __nv_bfloat16 hmul(__nv_bfloat16 a, __nv_bfloat16 b) { return __hmul(a, b); }
};

// 16-bit inputs/outputs with an FP32 shared workspace.
//
// The rotation must round to BF16/FP16 once, after the whole Givens sweep: a
// 16-bit workspace narrows the running activation after every stage, and the
// accumulated krot-stage rounding error is several times the single final
// rounding (#4317).  FP16 additionally has a narrow exponent range, so a
// partial sum above 65504 overflows to inf even when the final value is
// representable (#5634).  Channel scales are widened to FP32 before the
// multiply; an FP32 scale tensor is read without narrowing to FP16, which can
// turn a representable product into inf/NaN or zero before the sweep starts
// (#10239).  Every stage accumulates in FP32 here; store_group is the only
// place that narrows, matching apply_paro_rotation_reference.
template <typename scalar_t, typename Traits>
struct RotateAccess16BitFloatWorkspace {
  using pair_t = typename Traits::pair_t;

  // Each thread owns adjacent columns 2t and 2t+1.  An even row stride keeps
  // those columns aligned for the float2 row-pair view in apply_one, but it
  // also maps every column to an even bank offset.  When the stride is 4k+2,
  // XORing the low bit of the column index with its bit 4 swaps adjacent
  // columns for half of a warp and spreads its loads/stores across all 16
  // banks of the matching parity, halving the conflict replays.  Strides that
  // are multiples of 4 cannot cover more banks this way, so leave them alone.
  template <int ROW_STRIDE>
  __device__ __forceinline__ static int phys_col(int c) {
    if constexpr ((ROW_STRIDE % 4) == 2) {
      return c ^ ((c >> 4) & 1);
    } else {
      return c;
    }
  }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE, bool USE_SCALE>
  __device__ static void load_group(float *__restrict__ x_grp,
                                    const scalar_t *__restrict__ x,
                                    const scalar_t *__restrict__ scales, const int64_t s,
                                    const int64_t h, const int64_t row_base, const int g,
                                    const int t) {
    static_assert((ROW_STRIDE % 2) == 0, "ROW_STRIDE must be even for vectorized access");
    const int offset = GROUP_SIZE * g + 2 * t;
    const int col0 = phys_col<ROW_STRIDE>(2 * t) * ROW_STRIDE;
    const int col1 = phys_col<ROW_STRIDE>(2 * t + 1) * ROW_STRIDE;
    float2 scale_pair;
    if constexpr (USE_SCALE) {
      scale_pair = Traits::to_float2(*reinterpret_cast<const pair_t *>(scales + offset));
    } else {
      scale_pair = make_float2(1.0f, 1.0f);
    }
#pragma unroll
    for (int i = 0; i < CTA_M; i++) {
      const int64_t row = row_base + i;
      if (row < s) {
        const float2 x_pair =
            Traits::to_float2(*reinterpret_cast<const pair_t *>(x + row * h + offset));
        x_grp[col0 + i] = x_pair.x * scale_pair.x;
        x_grp[col1 + i] = x_pair.y * scale_pair.y;
      }
    }
  }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE, bool USE_SCALE>
  __device__ static void load_group_fp32(float *__restrict__ x_grp,
                                         const scalar_t *__restrict__ x,
                                         const float *__restrict__ scales, const int64_t s,
                                         const int64_t h, const int64_t row_base, const int g,
                                         const int t) {
    static_assert((ROW_STRIDE % 2) == 0, "ROW_STRIDE must be even for vectorized access");
    const int offset = GROUP_SIZE * g + 2 * t;
    const int col0 = phys_col<ROW_STRIDE>(2 * t) * ROW_STRIDE;
    const int col1 = phys_col<ROW_STRIDE>(2 * t + 1) * ROW_STRIDE;
    float2 scale_pair;
    if constexpr (USE_SCALE) {
      scale_pair = make_float2(scales[offset], scales[offset + 1]);
    } else {
      scale_pair = make_float2(1.0f, 1.0f);
    }
#pragma unroll
    for (int i = 0; i < CTA_M; i++) {
      const int64_t row = row_base + i;
      if (row < s) {
        const float2 x_pair =
            Traits::to_float2(*reinterpret_cast<const pair_t *>(x + row * h + offset));
        x_grp[col0 + i] = x_pair.x * scale_pair.x;
        x_grp[col1 + i] = x_pair.y * scale_pair.y;
      }
    }
  }

  template <int ROW_STRIDE, int KROT, int GROUP_SIZE>
  __device__ static void load_coeffs(float reg_theta[KROT], int reg_idx[KROT],
                                     const int16_t *__restrict__ idx_ij,
                                     const scalar_t *__restrict__ theta, const int64_t h,
                                     const int g, const int t) {
#pragma unroll
    for (int r = 0; r < KROT; r++) {
      reg_theta[r] = Traits::to_float(theta[r * h / 2 + g * GROUP_SIZE / 2 + t]);
      const int packed = *reinterpret_cast<const int *>(idx_ij + r * h + g * GROUP_SIZE + 2 * t);
      if constexpr ((ROW_STRIDE % 4) == 2) {
        // Mask and pre-apply the column permutation once per rotation so the
        // inner apply_one loop indexes the shared array directly.
        const int i = static_cast<uint16_t>(packed & 0xFFFF) % GROUP_SIZE;
        const int j = static_cast<uint16_t>((packed >> 16) & 0xFFFF) % GROUP_SIZE;
        reg_idx[r] = (phys_col<ROW_STRIDE>(j) << 16) | phys_col<ROW_STRIDE>(i);
      } else {
        reg_idx[r] = packed;
      }
    }
  }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE>
  __device__ static void apply_one(float *__restrict__ x_grp, const int ij, const float theta) {
    // Rows are contiguous in the workspace, so update a row pair at a time the
    // same way RotateAccessHalf does with half2.  ROW_STRIDE is always even
    // (ROW_PAD is 0 or 2 and CTA_M is a multiple of 4), which keeps the float2
    // view aligned relative to the 16-byte-aligned shared array.
    static_assert((CTA_M % 2) == 0, "CTA_M must be even for float2 row pairs");
    static_assert((ROW_STRIDE % 2) == 0, "ROW_STRIDE must be even for float2 row pairs");
    int i = static_cast<uint16_t>(ij & 0xFFFF);
    int j = static_cast<uint16_t>((ij >> 16) & 0xFFFF);
    if constexpr ((ROW_STRIDE % 4) != 2) {
      // The swizzled layouts were already masked and mapped by load_coeffs.
      i %= GROUP_SIZE;
      j %= GROUP_SIZE;
    }
    const int ci = i * ROW_STRIDE;
    const int cj = j * ROW_STRIDE;
    float s_, c_;
    __sincosf(theta, &s_, &c_);
#pragma unroll
    for (int m = 0; m < CTA_M / 2; ++m) {
      float2 *pi2 = reinterpret_cast<float2 *>(x_grp + ci + 2 * m);
      float2 *pj2 = reinterpret_cast<float2 *>(x_grp + cj + 2 * m);
      const float2 xi = *pi2;
      const float2 xj = *pj2;
      float2 yi, yj;
      yi.x = fmaf(c_, xi.x, s_ * xj.x);
      yi.y = fmaf(c_, xi.y, s_ * xj.y);
      yj.x = fmaf(c_, xj.x, -s_ * xi.x);
      yj.y = fmaf(c_, xj.y, -s_ * xi.y);
      *pi2 = yi;
      *pj2 = yj;
    }
  }

  template <int CTA_M, int ROW_STRIDE, int GROUP_SIZE>
  __device__ static void store_group(scalar_t *__restrict__ out,
                                     const float *__restrict__ x_grp, const int64_t s,
                                     const int64_t h,
                                     const int64_t row_base, const int g, const int t) {
    static_assert((ROW_STRIDE % 2) == 0, "ROW_STRIDE must be even for vectorized access");
    const int base = GROUP_SIZE * g + 2 * t;
    const int col0 = phys_col<ROW_STRIDE>(2 * t) * ROW_STRIDE;
    const int col1 = phys_col<ROW_STRIDE>(2 * t + 1) * ROW_STRIDE;
#pragma unroll
    for (int i = 0; i < CTA_M; i++) {
      const int64_t row = row_base + i;
      if (row < s) {
        *reinterpret_cast<pair_t *>(out + row * h + base) =
            Traits::from_floats(x_grp[col0 + i], x_grp[col1 + i]);
      }
    }
  }
};

using RotateAccessBFloat16FloatWorkspace =
    RotateAccess16BitFloatWorkspace<__nv_bfloat16, BFloat16Traits>;
using RotateAccessHalfFloatWorkspace = RotateAccess16BitFloatWorkspace<__half, HalfTraits>;
