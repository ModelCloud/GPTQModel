// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// HIP-only NF28/NF57 kernels tuned for RDNA4 (gfx1201, wave64).
//
// The portable ``nfx_device.cu`` unpacks one bit at a time and reduces with a
// 256-thread shared-memory tree.  This translation unit targets AMD:
//
//   * word-at-a-time bit extraction (``__brev``) instead of the per-bit loop;
//   * four 64-lane wavefronts cooperate on one output column (split-K), each
//     reducing with six ``__shfl_xor_sync`` steps; the four wave partials meet
//     in LDS;
//   * vectorized decode stores (two ``float4`` / four ``uint4`` per group) and
//     vectorized activation loads;
//   * NF57 has both a native-double path and the two-limb / three-product
//     double-double path from ``gptqmodel_nfx/mlx.py``.
//
// The whole file is inert when compiled by nvcc.

#if defined(__HIP_PLATFORM_AMD__)

#include <torch/extension.h>

#include <hip/hip_runtime.h>

#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>

#include "nfx_gpu_checks.h"

#define NFX_HIP_CHECK(call)                                                    \
  do {                                                                         \
    hipError_t err__ = (call);                                                 \
    TORCH_CHECK(err__ == hipSuccess, "NFX HIP kernel launch failed: ",          \
                hipGetErrorString(err__));                                     \
  } while (0)

namespace {

#ifndef NFX_WAVE
#define NFX_WAVE 64
#endif

constexpr int kWave = NFX_WAVE;
constexpr int kThreads = 256;
constexpr int kWaves = kThreads / kWave;

// ---------------------------------------------------------------------------
// Fast group bit extraction.
//
// The format header unpacks one bit at a time.  Reading aligned 32/64-bit
// words and undoing the MSB-first order with a single BREV gives the same
// result in a handful of instructions.

__device__ __forceinline__ uint32_t nfx_bits32(const uint32_t* w, uint32_t bit, uint32_t width) {
  const uint32_t i = bit >> 5;
  const uint32_t s = bit & 31u;
  uint64_t v = (uint64_t)w[i] >> s;
  if (s + width > 32u) v |= (uint64_t)w[i + 1] << (32u - s);
  return __brev((uint32_t)(v & ((1u << width) - 1u))) >> (32u - width);
}

__device__ __forceinline__ uint64_t nfx_bits64(const uint64_t* w, uint32_t bit, uint32_t width) {
  const uint32_t i = bit >> 6;
  const uint32_t s = bit & 63u;
  uint64_t v = w[i] >> s;
  if (s != 0u && s + width > 64u) v |= w[i + 1] << (64u - s);
  v &= (width >= 64u) ? ~0ull : ((1ull << width) - 1ull);
  return __brevll(v) >> (64u - width);
}

// NF28 groups are 28 bytes: every group start is 4-byte aligned and seven
// 32-bit words cover the group exactly.
__device__ __forceinline__ void nfx_group28_fast(const uint8_t* __restrict__ g, uint32_t exp_base,
                                                 NfxEscapes<uint32_t> escapes,
                                                 uint32_t* out8) {
  const uint32_t* w = reinterpret_cast<const uint32_t*>(g);
  uint32_t meta[NFX_GROUP];
  uint32_t mant[NFX_GROUP];
  bool escaped = true;
#pragma unroll
  for (int i = 0; i < NFX_GROUP; ++i) {
    meta[i] = nfx_bits32(w, (uint32_t)(5 * i), 5u);
    mant[i] = nfx_bits32(w, (uint32_t)(40 + 23 * i), 23u);
    if (meta[i] != 0u) escaped = false;
  }
  if (escaped) {
    escapes.decode(g, out8);
    return;
  }
#pragma unroll
  for (int i = 0; i < NFX_GROUP; ++i) {
    const uint32_t sign = meta[i] >> NFX_DELTA_BITS;
    const uint32_t offset = meta[i] & ((1u << NFX_DELTA_BITS) - 1u);
    const uint32_t exponent = 2u * exp_base + offset;
    out8[i] = (sign << (NF28_TOTAL_BITS - 1)) | (exponent << NF28_MANTISSA_BITS) | mant[i];
  }
}

// NF57 groups are 57 bytes, so the start is not 8-byte aligned.  Load an
// aligned 64-byte window that contains the group; clamp it inside the buffer.
__device__ __forceinline__ void nfx_group57_fast(const uint8_t* __restrict__ g,
                                                 const uint8_t* __restrict__ packed,
                                                 int64_t total_bytes, uint32_t exp_base,
                                                 NfxEscapes<uint64_t> escapes,
                                                 uint64_t* out8) {
  const int64_t off = (int64_t)(g - packed);
  int64_t woff = off & ~(int64_t)7;
  if (total_bytes - woff < 64) {
    nfx_decode_group57(g, exp_base, escapes, out8);
    return;
  }
  const uint64_t* w = reinterpret_cast<const uint64_t*>(packed + woff);
  const uint32_t bit0 = (uint32_t)(off - woff) * 8u;
  uint64_t meta[NFX_GROUP];
  uint64_t mant[NFX_GROUP];
  bool escaped = true;
#pragma unroll
  for (int i = 0; i < NFX_GROUP; ++i) {
    meta[i] = nfx_bits64(w, bit0 + (uint32_t)(5 * i), 5u);
    mant[i] = nfx_bits64(w, bit0 + (uint32_t)(40 + 52 * i), 52u);
    if (meta[i] != 0ull) escaped = false;
  }
  if (escaped) {
    escapes.decode(g, out8);
    return;
  }
#pragma unroll
  for (int i = 0; i < NFX_GROUP; ++i) {
    const uint64_t sign = meta[i] >> NFX_DELTA_BITS;
    const uint64_t offset = meta[i] & ((1ull << NFX_DELTA_BITS) - 1ull);
    const uint64_t exponent = 2ull * (uint64_t)exp_base + offset;
    out8[i] = (sign << (NF57_TOTAL_BITS - 1)) | (exponent << NF57_MANTISSA_BITS) | mant[i];
  }
}

// ---------------------------------------------------------------------------
// Wave reductions.

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int off = kWave / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, off, kWave);
  }
  return v;
}

__device__ __forceinline__ double wave_sum(double v) {
#pragma unroll
  for (int off = kWave / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, off, kWave);
  }
  return v;
}

__device__ __forceinline__ void wave_sum_dd(float& hi, float& lo) {
#pragma unroll
  for (int off = kWave / 2; off > 0; off >>= 1) {
    const float b = __shfl_xor_sync(0xffffffffffffffffULL, hi, off, kWave);
    const float be = __shfl_xor_sync(0xffffffffffffffffULL, lo, off, kWave);
    nfx_dd_add(hi, lo, b, be);
  }
}

__device__ __forceinline__ void split2(double v, float& hi, float& lo) {
  hi = (float)v;
  lo = (float)(v - (double)hi);
}

inline int64_t ceil_div(int64_t a, int64_t b) { return a / b + (a % b != 0); }

// ---------------------------------------------------------------------------
// Decode: one thread per eight-value group.  A group index is exactly the
// output offset in eight-value units, so no row/column division is needed.

__global__ void cutlass_decode28_kernel(const uint8_t* __restrict__ packed,
                                NfxEscapes<uint32_t> escapes, uint32_t exp_base,
                                int64_t groups, float* __restrict__ out) {
  const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= groups) return;
  uint32_t bits[NFX_GROUP];
  nfx_group28_fast(packed + gid * NF28_GROUP_BYTES, exp_base, escapes, bits);
  float4* dst = reinterpret_cast<float4*>(out + gid * NFX_GROUP);
  dst[0] = make_float4(__uint_as_float(bits[0]), __uint_as_float(bits[1]),
                       __uint_as_float(bits[2]), __uint_as_float(bits[3]));
  dst[1] = make_float4(__uint_as_float(bits[4]), __uint_as_float(bits[5]),
                       __uint_as_float(bits[6]), __uint_as_float(bits[7]));
}

__global__ void cutlass_decode57_kernel(const uint8_t* __restrict__ packed,
                                NfxEscapes<uint64_t> escapes, uint32_t exp_base,
                                int64_t total_bytes, int64_t groups,
                                uint64_t* __restrict__ out) {
  const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= groups) return;
  uint64_t bits[NFX_GROUP];
  nfx_group57_fast(packed + gid * NF57_GROUP_BYTES, packed, total_bytes, exp_base, escapes, bits);
  uint4* dst = reinterpret_cast<uint4*>(out + gid * NFX_GROUP);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint64_t lo = bits[2 * i];
    const uint64_t hi = bits[2 * i + 1];
    dst[i] = make_uint4((uint32_t)lo, (uint32_t)(lo >> 32),
                        (uint32_t)hi, (uint32_t)(hi >> 32));
  }
}

// ---------------------------------------------------------------------------
// Linear: four wavefronts split the K axis of one output column.

template <int MT>
__global__ void cutlass_linear28_kernel(const float* __restrict__ x, const uint8_t* __restrict__ packed,
                                NfxEscapes<uint32_t> escapes, uint32_t exp_base,
                                const float* __restrict__ bias, int64_t m_rows, int64_t n_cols,
                                int64_t k, float* __restrict__ out) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const int64_t n = blockIdx.x % n_cols;
  const int64_t m0 = (blockIdx.x / n_cols) * MT;
  const int64_t groups_per_row = k / NFX_GROUP;
  const bool full = (m0 + MT) <= m_rows;

  float acc[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j] = 0.0f;

  const uint8_t* wrow = packed + n * groups_per_row * NF28_GROUP_BYTES;
  for (int64_t g = (int64_t)wave * kWave + lane; g < groups_per_row; g += kWaves * kWave) {
    uint32_t bits[NFX_GROUP];
    nfx_group28_fast(wrow + g * NF28_GROUP_BYTES, exp_base, escapes, bits);
    const int64_t col = g * NFX_GROUP;
    if (full) {
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        const float4* xr = reinterpret_cast<const float4*>(x + (m0 + j) * k + col);
        const float4 a = xr[0];
        const float4 b = xr[1];
        acc[j] = fmaf(a.x, __uint_as_float(bits[0]), acc[j]);
        acc[j] = fmaf(a.y, __uint_as_float(bits[1]), acc[j]);
        acc[j] = fmaf(a.z, __uint_as_float(bits[2]), acc[j]);
        acc[j] = fmaf(a.w, __uint_as_float(bits[3]), acc[j]);
        acc[j] = fmaf(b.x, __uint_as_float(bits[4]), acc[j]);
        acc[j] = fmaf(b.y, __uint_as_float(bits[5]), acc[j]);
        acc[j] = fmaf(b.z, __uint_as_float(bits[6]), acc[j]);
        acc[j] = fmaf(b.w, __uint_as_float(bits[7]), acc[j]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        if (m0 + j >= m_rows) break;
        const float4* xr = reinterpret_cast<const float4*>(x + (m0 + j) * k + col);
        const float4 a = xr[0];
        const float4 b = xr[1];
        acc[j] = fmaf(a.x, __uint_as_float(bits[0]), acc[j]);
        acc[j] = fmaf(a.y, __uint_as_float(bits[1]), acc[j]);
        acc[j] = fmaf(a.z, __uint_as_float(bits[2]), acc[j]);
        acc[j] = fmaf(a.w, __uint_as_float(bits[3]), acc[j]);
        acc[j] = fmaf(b.x, __uint_as_float(bits[4]), acc[j]);
        acc[j] = fmaf(b.y, __uint_as_float(bits[5]), acc[j]);
        acc[j] = fmaf(b.z, __uint_as_float(bits[6]), acc[j]);
        acc[j] = fmaf(b.w, __uint_as_float(bits[7]), acc[j]);
      }
    }
  }

#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j] = wave_sum(acc[j]);

  __shared__ float sh[MT][kWaves];
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < MT; ++j) sh[j][wave] = acc[j];
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      float v = sh[j][0];
#pragma unroll
      for (int w = 1; w < kWaves; ++w) v += sh[j][w];
      const int64_t m = m0 + j;
      if (m < m_rows) out[m * n_cols + n] = v + bias[n];
    }
  }
}

// ---------------------------------------------------------------------------
// NF57 linear, native double.

template <int MT>
__global__ void cutlass_linear57_native_kernel(const double* __restrict__ x,
                                       const uint8_t* __restrict__ packed,
                                       NfxEscapes<uint64_t> escapes, uint32_t exp_base,
                                       int64_t total_bytes, const double* __restrict__ bias,
                                       int64_t m_rows, int64_t n_cols, int64_t k,
                                       double* __restrict__ out) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const int64_t n = blockIdx.x % n_cols;
  const int64_t m0 = (blockIdx.x / n_cols) * MT;
  const int64_t groups_per_row = k / NFX_GROUP;
  const bool full = (m0 + MT) <= m_rows;

  double acc[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j] = 0.0;

  const uint8_t* wrow = packed + n * groups_per_row * NF57_GROUP_BYTES;
  for (int64_t g = (int64_t)wave * kWave + lane; g < groups_per_row; g += kWaves * kWave) {
    uint64_t bits[NFX_GROUP];
    nfx_group57_fast(wrow + g * NF57_GROUP_BYTES, packed, total_bytes, exp_base, escapes, bits);
    const int64_t col = g * NFX_GROUP;
    if (full) {
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        const double2* xr = reinterpret_cast<const double2*>(x + (m0 + j) * k + col);
        const double2 a = xr[0];
        const double2 b = xr[1];
        const double2 c = xr[2];
        const double2 d = xr[3];
        acc[j] = fma(a.x, __longlong_as_double((long long)bits[0]), acc[j]);
        acc[j] = fma(a.y, __longlong_as_double((long long)bits[1]), acc[j]);
        acc[j] = fma(b.x, __longlong_as_double((long long)bits[2]), acc[j]);
        acc[j] = fma(b.y, __longlong_as_double((long long)bits[3]), acc[j]);
        acc[j] = fma(c.x, __longlong_as_double((long long)bits[4]), acc[j]);
        acc[j] = fma(c.y, __longlong_as_double((long long)bits[5]), acc[j]);
        acc[j] = fma(d.x, __longlong_as_double((long long)bits[6]), acc[j]);
        acc[j] = fma(d.y, __longlong_as_double(bits[7]), acc[j]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        if (m0 + j >= m_rows) break;
        const double* xr = x + (m0 + j) * k + col;
#pragma unroll
        for (int i = 0; i < NFX_GROUP; ++i) {
          acc[j] = fma(xr[i], __longlong_as_double((long long)bits[i]), acc[j]);
        }
      }
    }
  }

#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j] = wave_sum(acc[j]);

  __shared__ double sh[MT][kWaves];
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < MT; ++j) sh[j][wave] = acc[j];
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      double v = sh[j][0];
#pragma unroll
      for (int w = 1; w < kWaves; ++w) v += sh[j][w];
      const int64_t m = m0 + j;
      if (m < m_rows) out[m * n_cols + n] = v + bias[n];
    }
  }
}

// ---------------------------------------------------------------------------
// NF57 linear, two-limb / three-product double-double emulation.

template <int MT>
__global__ void cutlass_linear57_dd_kernel(const double* __restrict__ x,
                                   const uint8_t* __restrict__ packed,
                                   NfxEscapes<uint64_t> escapes, uint32_t exp_base,
                                   int64_t total_bytes, const double* __restrict__ bias,
                                   int64_t m_rows, int64_t n_cols, int64_t k,
                                   double* __restrict__ out) {
  const int tid = threadIdx.x;
  const int lane = tid & (kWave - 1);
  const int wave = tid / kWave;
  const int64_t n = blockIdx.x % n_cols;
  const int64_t m0 = (blockIdx.x / n_cols) * MT;
  const int64_t groups_per_row = k / NFX_GROUP;
  const bool full = (m0 + MT) <= m_rows;

  float acc_hi[MT];
  float acc_lo[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    acc_hi[j] = 0.0f;
    acc_lo[j] = 0.0f;
  }

  const uint8_t* wrow = packed + n * groups_per_row * NF57_GROUP_BYTES;
  for (int64_t g = (int64_t)wave * kWave + lane; g < groups_per_row; g += kWaves * kWave) {
    uint64_t bits[NFX_GROUP];
    nfx_group57_fast(wrow + g * NF57_GROUP_BYTES, packed, total_bytes, exp_base, escapes, bits);
    float w0[NFX_GROUP];
    float w1[NFX_GROUP];
#pragma unroll
    for (int i = 0; i < NFX_GROUP; ++i) {
      split2(__longlong_as_double((long long)bits[i]), w0[i], w1[i]);
    }
    const int64_t col = g * NFX_GROUP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      if (!full && m0 + j >= m_rows) break;
      const double* xr = x + (m0 + j) * k + col;
#pragma unroll
      for (int i = 0; i < NFX_GROUP; ++i) {
        float x0, x1;
        split2(xr[i], x0, x1);
        // Explicit rounding intrinsics: -ffp-contract=off is required so
        // these residual FMAs are not folded into the product.
        const float p0 = __fmul_rn(x0, w0[i]);
        const float e0 = __fmaf_rn(x0, w0[i], -p0);
        const float p1 = __fmul_rn(x1, w0[i]);
        const float e1 = __fmaf_rn(x1, w0[i], -p1);
        const float p2 = __fmul_rn(x0, w1[i]);
        const float e2 = __fmaf_rn(x0, w1[i], -p2);
        nfx_dd_add(acc_hi[j], acc_lo[j], p0, e0);
        nfx_dd_add(acc_hi[j], acc_lo[j], p1, e1);
        nfx_dd_add(acc_hi[j], acc_lo[j], p2, e2);
      }
    }
  }

#pragma unroll
  for (int j = 0; j < MT; ++j) wave_sum_dd(acc_hi[j], acc_lo[j]);

  __shared__ float sh_hi[MT][kWaves];
  __shared__ float sh_lo[MT][kWaves];
  if (lane == 0) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      sh_hi[j][wave] = acc_hi[j];
      sh_lo[j][wave] = acc_lo[j];
    }
  }
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      float hi = sh_hi[j][0];
      float lo = sh_lo[j][0];
#pragma unroll
      for (int w = 1; w < kWaves; ++w) nfx_dd_add(hi, lo, sh_hi[j][w], sh_lo[j][w]);
      const int64_t m = m0 + j;
      if (m < m_rows) out[m * n_cols + n] = (double)hi + (double)lo + bias[n];
    }
  }
}

template <int MT>
void launch_linear57_native(const double* x, const uint8_t* packed, NfxEscapes<uint64_t> escapes,
                            uint32_t exp_base, int64_t total_bytes, const double* bias,
                            int64_t m_rows, int64_t n_cols, int64_t k, double* out) {
  const int64_t blocks = ceil_div(m_rows, MT) * n_cols;
  cutlass_linear57_native_kernel<MT><<<checked_blocks(blocks), kThreads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(x, packed, escapes, exp_base,
                                                        total_bytes, bias, m_rows, n_cols, k, out);
}

template <int MT>
void launch_linear57_dd(const double* x, const uint8_t* packed, NfxEscapes<uint64_t> escapes,
                        uint32_t exp_base, int64_t total_bytes, const double* bias,
                        int64_t m_rows, int64_t n_cols, int64_t k, double* out) {
  const int64_t blocks = ceil_div(m_rows, MT) * n_cols;
  cutlass_linear57_dd_kernel<MT><<<checked_blocks(blocks), kThreads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(x, packed, escapes, exp_base,
                                                    total_bytes, bias, m_rows, n_cols, k, out);
}
template <int MT>
void launch_linear28(const float* x, const uint8_t* packed, NfxEscapes<uint32_t> escapes,
                     uint32_t exp_base, const float* bias, int64_t m_rows, int64_t n_cols,
                     int64_t k, float* out) {
  const int64_t blocks = ceil_div(m_rows, MT) * n_cols;
  cutlass_linear28_kernel<MT><<<checked_blocks(blocks), kThreads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(x, packed, escapes, exp_base, bias, m_rows,
                                                 n_cols, k, out);
}

}  // namespace

torch::Tensor nfx_decode28(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base, int64_t n,
                           int64_t k) {
  check_weight(packed, escapes, exp_base, n, k, NF28_GROUP_BYTES, 4);
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out = torch::empty({n, k}, packed.options().dtype(torch::kFloat32));
  const int64_t groups = n * (k / NFX_GROUP);
  if (groups == 0) return out;
  const int blocks = checked_blocks(ceil_div(groups, kThreads));
  cutlass_decode28_kernel<<<blocks, kThreads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
      packed.data_ptr<uint8_t>(), NfxEscapes<uint32_t>{reinterpret_cast<const uint32_t*>(escapes.data_ptr<int32_t>()), escapes.size(0)},
      (uint32_t)exp_base, groups, out.data_ptr<float>());
  NFX_HIP_CHECK(hipGetLastError());
  return out;
}

torch::Tensor nfx_decode57_bits(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                                int64_t n, int64_t k) {
  check_weight(packed, escapes, exp_base, n, k, NF57_GROUP_BYTES, 8);
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out = torch::empty({n, k}, packed.options().dtype(torch::kInt64));
  const int64_t groups = n * (k / NFX_GROUP);
  if (groups == 0) return out;
  const int blocks = checked_blocks(ceil_div(groups, kThreads));
  cutlass_decode57_kernel<<<blocks, kThreads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
      packed.data_ptr<uint8_t>(), NfxEscapes<uint64_t>{reinterpret_cast<const uint64_t*>(escapes.data_ptr<int64_t>()), escapes.size(0)},
      (uint32_t)exp_base, packed.numel(), groups,
      reinterpret_cast<uint64_t*>(out.data_ptr<int64_t>()));
  NFX_HIP_CHECK(hipGetLastError());
  return out;
}

torch::Tensor nfx_linear28(torch::Tensor x, torch::Tensor packed, torch::Tensor escapes,
                           int64_t exp_base, torch::Tensor bias, int64_t mtile) {
  check_linear(x, packed, bias, torch::kFloat32);
  const int64_t m_rows = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n_cols = packed.size(0);
  check_weight(packed, escapes, exp_base, n_cols, k, NF28_GROUP_BYTES, 4);
  TORCH_CHECK(mtile == 1 || mtile == 2 || mtile == 4 || mtile == 8 || mtile == 16, "unsupported mtile");
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out = torch::empty({m_rows, n_cols}, x.options());
  if (out.numel() == 0) return out;
  if (k == 0) return out.copy_(bias);
  const auto esc = NfxEscapes<uint32_t>{reinterpret_cast<const uint32_t*>(escapes.data_ptr<int32_t>()), escapes.size(0)};
  const float* xp = x.data_ptr<float>();
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const float* bp = bias.data_ptr<float>();
  float* op = out.data_ptr<float>();
  switch (m_rows == 1 && k <= 4096 ? 1 : mtile) {
    case 1: launch_linear28<1>(xp, wp, esc, (uint32_t)exp_base, bp, m_rows, n_cols, k, op); break;
    case 2: launch_linear28<2>(xp, wp, esc, (uint32_t)exp_base, bp, m_rows, n_cols, k, op); break;
    case 4: launch_linear28<4>(xp, wp, esc, (uint32_t)exp_base, bp, m_rows, n_cols, k, op); break;
    case 16: launch_linear28<16>(xp, wp, esc, (uint32_t)exp_base, bp, m_rows, n_cols, k, op); break;
    default: launch_linear28<8>(xp, wp, esc, (uint32_t)exp_base, bp, m_rows, n_cols, k, op); break;
  }
  NFX_HIP_CHECK(hipGetLastError());
  return out;
}

torch::Tensor nfx_linear57(torch::Tensor x, torch::Tensor packed, torch::Tensor escapes,
                           int64_t exp_base, torch::Tensor bias, int64_t mtile, int64_t mode) {
  check_linear(x, packed, bias, torch::kFloat64);
  const int64_t m_rows = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n_cols = packed.size(0);
  check_weight(packed, escapes, exp_base, n_cols, k, NF57_GROUP_BYTES, 8);
  TORCH_CHECK(mtile == 1 || mtile == 2 || mtile == 4 || mtile == 8 || mtile == 16, "unsupported mtile");
  TORCH_CHECK(mode >= 0 && mode <= 2, "invalid mode");
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out = torch::empty({m_rows, n_cols}, x.options());
  if (out.numel() == 0) return out;
  if (k == 0) return out.copy_(bias);
  const auto esc = NfxEscapes<uint64_t>{reinterpret_cast<const uint64_t*>(escapes.data_ptr<int64_t>()), escapes.size(0)};
  const double* xp = x.data_ptr<double>();
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const double* bp = bias.data_ptr<double>();
  double* op = out.data_ptr<double>();
  const int64_t total_bytes = packed.numel();
  if (mode == 2) {
    switch (mtile) {
      case 1: launch_linear57_dd<1>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                       bp, m_rows, n_cols, k, op); break;
      case 2: launch_linear57_dd<2>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                       bp, m_rows, n_cols, k, op); break;
      case 4: launch_linear57_dd<4>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                       bp, m_rows, n_cols, k, op); break;
      case 16: launch_linear57_dd<16>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                       bp, m_rows, n_cols, k, op); break;
      default: launch_linear57_dd<8>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                     bp, m_rows, n_cols, k, op); break;
    }
  } else {
    switch (m_rows == 1 && k <= 4096 ? 1 : mtile) {
      case 1: launch_linear57_native<1>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                           bp, m_rows, n_cols, k, op); break;
      case 2: launch_linear57_native<2>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                           bp, m_rows, n_cols, k, op); break;
      case 4: launch_linear57_native<4>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                           bp, m_rows, n_cols, k, op); break;
      case 16: launch_linear57_native<16>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                           bp, m_rows, n_cols, k, op); break;
      default: launch_linear57_native<8>(xp, wp, esc, (uint32_t)exp_base, total_bytes,
                                         bp, m_rows, n_cols, k, op); break;
    }
  }
  NFX_HIP_CHECK(hipGetLastError());
  return out;
}

#include "nfx_hip_plane_gemv.h"
#include "nfx_tiled_gemv.h"

#include "nfx_triangular.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tiled28_gemv", &nfx_tiled28_gemv, "Single-row tiled NF28 projection");
  m.def("flat28_gemv", &nfx_flat28_gemv, "Single-row flat NF28 projection");
  m.def("decode28", &nfx_decode28, "Decode NF28 to float32");
  m.def("decode57_bits", &nfx_decode57_bits, "Decode NF57 to raw uint64 bits");
  m.def("linear28", &nfx_linear28, "NF28 fp32 linear");
  m.def("linear57", &nfx_linear57, "NF57 fp64 linear", py::arg("x"), py::arg("packed"),
        py::arg("escapes"), py::arg("exp_base"), py::arg("bias"), py::arg("mtile") = 8,
        py::arg("mode") = 0);
  m.def("triangular28", &nfx_triangular28, "Fused NF28 decode + triangular solve");
  m.def("triangular57", &nfx_triangular57, "Fused NF57 decode + triangular solve");
  m.def("triangular12", &nfx_triangular12, "Fused NF12 decode + triangular solve");
}

#endif  // defined(__HIP_PLATFORM_AMD__)
