// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Hand-written CUDA kernels for MDBF v1 inference on SM89 (RTX 4090).
//
// The kernels consume the packed checkpoint buffers directly. Small batches
// decode factors while accumulating GEMV results so no expanded factor is
// materialized; large batches decode into per-call scratch and hand only the
// dense matrix products to cuBLAS in sm89_ops.cpp.

#include "sm89.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kDecodeBlock = 256;
constexpr int kDecodeVecBlock = 512;
constexpr int kTileJ = 128;
constexpr int kZuThreads = 128;
constexpr int kZuWarps = kZuThreads / 32;
constexpr int kMaxSmallM = 8;
constexpr int64_t kGridYMax = 65535;

template <typename T>
__device__ __forceinline__ float to_float(T value);
template <>
__device__ __forceinline__ float to_float<float>(float value) {
  return value;
}
template <>
__device__ __forceinline__ float to_float<__half>(__half value) {
  return __half2float(value);
}
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T from_float(float value);
template <>
__device__ __forceinline__ float from_float<float>(float value) {
  return value;
}
template <>
__device__ __forceinline__ __half from_float<__half>(float value) {
  return __float2half_rn(value);
}
template <>
__device__ __forceinline__
__nv_bfloat16 from_float<__nv_bfloat16>(float value) {
  return __float2bfloat16_rn(value);
}

__device__ __forceinline__
uint4 pack_half8(const __half* values) {
  uint4 packed;
  packed.x = static_cast<uint32_t>(__half_as_ushort(values[0])) |
             (static_cast<uint32_t>(__half_as_ushort(values[1])) << 16);
  packed.y = static_cast<uint32_t>(__half_as_ushort(values[2])) |
             (static_cast<uint32_t>(__half_as_ushort(values[3])) << 16);
  packed.z = static_cast<uint32_t>(__half_as_ushort(values[4])) |
             (static_cast<uint32_t>(__half_as_ushort(values[5])) << 16);
  packed.w = static_cast<uint32_t>(__half_as_ushort(values[6])) |
             (static_cast<uint32_t>(__half_as_ushort(values[7])) << 16);
  return packed;
}

template <int ENV>
__device__ __forceinline__ float factor_amplitude(
    const __half* __restrict__ row_envelopes,
    const __half* __restrict__ rank_envelopes,
    int64_t row,
    int64_t col,
    int envelopes) {
  float amplitude = 0.0f;
  if constexpr (ENV > 0) {
    const __half* row_env = row_envelopes + row * ENV;
    const __half* rank_env = rank_envelopes + col * ENV;
#pragma unroll
    for (int e = 0; e < ENV; ++e) {
      amplitude += __half2float(row_env[e]) * __half2float(rank_env[e]);
    }
  } else {
    const __half* row_env = row_envelopes + row * envelopes;
    const __half* rank_env = rank_envelopes + col * envelopes;
    for (int e = 0; e < envelopes; ++e) {
      amplitude += __half2float(row_env[e]) * __half2float(rank_env[e]);
    }
  }
  return amplitude;
}

template <int ENV>
__device__ __forceinline__ float signed_factor(
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_envelopes,
    const __half* __restrict__ rank_envelopes,
    int64_t row,
    int64_t col,
    int64_t rank,
    int envelopes) {
  const float amplitude = factor_amplitude<ENV>(
      row_envelopes, rank_envelopes, row, col, envelopes);
  const int64_t bit = row * rank + col;
  const uint8_t packed = signs[bit >> 3];
  const bool negative = ((packed >> (bit & 7)) & 1) != 0;
  return negative ? -amplitude : amplitude;
}

template <int ENV>
__global__ void cutlass_decode_fp32_scalar_kernel(
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_envelopes,
    const __half* __restrict__ rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    float* __restrict__ out) {
  const int64_t row = static_cast<int64_t>(blockIdx.z) * kGridYMax + blockIdx.y;
  const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows || col >= rank) return;
  const int64_t idx = row * rank + col;
  const float amplitude = factor_amplitude<ENV>(
      row_envelopes, rank_envelopes, row, col, envelopes);
  const uint8_t packed = signs[idx >> 3];
  const bool negative = ((packed >> (idx & 7)) & 1) != 0;
  out[idx] = negative ? -amplitude : amplitude;
}

template <int ENV>
__global__ void cutlass_decode_fp32_vec4_kernel(
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_envelopes,
    const __half* __restrict__ rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    float* __restrict__ out) {
  const int64_t row = static_cast<int64_t>(blockIdx.z) * kGridYMax + blockIdx.y;
  const int64_t vec_col =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (row >= rows || vec_col >= rank) return;
  const int64_t base = row * rank + vec_col;
  const uint8_t packed = signs[base >> 3];
  const int shift = static_cast<int>(base & 7);
  float row_amp[ENV > 0 ? ENV : 1];
  if constexpr (ENV > 0) {
    const __half* row_env = row_envelopes + row * ENV;
#pragma unroll
    for (int e = 0; e < ENV; ++e) row_amp[e] = __half2float(row_env[e]);
  }
  float values[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int64_t col = vec_col + t;
    float amplitude = 0.0f;
    if constexpr (ENV > 0) {
      const __half* rank_env = rank_envelopes + col * ENV;
#pragma unroll
      for (int e = 0; e < ENV; ++e) {
        amplitude += row_amp[e] * __half2float(rank_env[e]);
      }
    } else {
      const __half* row_env = row_envelopes + row * envelopes;
      const __half* rank_env = rank_envelopes + col * envelopes;
      for (int e = 0; e < envelopes; ++e) {
        amplitude += __half2float(row_env[e]) * __half2float(rank_env[e]);
      }
    }
    const bool negative = ((packed >> (shift + t)) & 1) != 0;
    values[t] = negative ? -amplitude : amplitude;
  }
  reinterpret_cast<float4*>(out + base)[0] =
      make_float4(values[0], values[1], values[2], values[3]);
}

template <int ENV>
__global__ void cutlass_decode_pair_scalar_kernel(
    const uint8_t* __restrict__ signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    __half* __restrict__ out_hi,
    __half* __restrict__ out_lo) {
  const int64_t row = static_cast<int64_t>(blockIdx.z) * kGridYMax + blockIdx.y;
  const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows || col >= rank) return;
  const int64_t idx = row * rank + col;
  const float value = signed_factor<ENV>(
      signs, row_envelopes, rank_envelopes, row, col, rank, envelopes);
  const __half high = __float2half_rn(value);
  out_hi[idx] = high;
  out_lo[idx] = __float2half_rn(value - __half2float(high));
}

template <int ENV>
__global__ void cutlass_decode_pair_vec8_kernel(
    const uint8_t* __restrict__ signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    __half* __restrict__ out_hi,
    __half* __restrict__ out_lo) {
  const int64_t row = static_cast<int64_t>(blockIdx.z) * kGridYMax + blockIdx.y;
  const int64_t vec_col =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (row >= rows || vec_col >= rank) return;
  const int64_t base = row * rank + vec_col;
  const uint8_t packed = signs[base >> 3];
  float row_amp[ENV > 0 ? ENV : 1];
  if constexpr (ENV > 0) {
    const __half* row_env = row_envelopes + row * ENV;
#pragma unroll
    for (int e = 0; e < ENV; ++e) row_amp[e] = __half2float(row_env[e]);
  }
  __half high[8];
  __half low[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    const int64_t col = vec_col + t;
    float amplitude = 0.0f;
    if constexpr (ENV > 0) {
      const __half* rank_env = rank_envelopes + col * ENV;
#pragma unroll
      for (int e = 0; e < ENV; ++e) {
        amplitude += row_amp[e] * __half2float(rank_env[e]);
      }
    } else {
      const __half* row_env = row_envelopes + row * envelopes;
      const __half* rank_env = rank_envelopes + col * envelopes;
      for (int e = 0 ; e < envelopes; ++e) {
        amplitude += __half2float(row_env[e]) * __half2float(rank_env[e]);
      }
    }
    const bool negative = ((packed >> t) & 1) != 0;
    const float value = negative ? -amplitude : amplitude;
    high[t] = __float2half_rn(value);
    low[t] = __float2half_rn(value - __half2float(high[t]));
  }
  const uint4 high_packed = pack_half8(high);
  const uint4 low_packed = pack_half8(low);
  reinterpret_cast<uint4*>(out_hi + base)[0] = high_packed;
  reinterpret_cast<uint4*>(out_lo + base)[0] = low_packed;
}

__global__ void cutlass_split_pair_kernel(
    const float* __restrict__ src,
    __half* __restrict__ out_hi,
    __half* __restrict__ out_lo,
    int64_t total) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const float value = src[idx];
  const __half high = __float2half_rn(value);
  out_hi[idx] = high;
  out_lo[idx] = __float2half_rn(value - __half2float(high));
}

__global__ void cutlass_absmax_kernel(
    const float* __restrict__ src,
    float* __restrict__ out,
    int64_t total) {
  float local = 0.0f;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
       idx < total; idx += stride) {
    local = fmaxf(local, fabsf(src[idx]));
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
  }
  __shared__ float warp_max[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) warp_max[warp] = local;
  __syncthreads();
  if (warp == 0) {
    const int warps = (blockDim.x + 31) >> 5;
    float value = lane < warps ? warp_max[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    if (lane == 0) {
      atomicMax(reinterpret_cast<unsigned int*>(out), __float_as_uint(value));
    }
  }
}

__global__ void cutlass_split_pair_scaled_kernel(
    const float* __restrict__ src,
    const float* __restrict__ max_abs,
    __half* __restrict__ out_hi,
    __half* __restrict__ out_lo,
    float* __restrict__ scale_out,
    int64_t total,
    float limit) {
  const float maximum = max_abs[0];
  const float scale = maximum > limit ? limit / maximum : 1.0f;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    scale_out[0] = scale;
    scale_out[1] = 1.0f / scale;
  }
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const float value = src[idx] * scale;
  const __half high = __float2half_rn(value);
  out_hi[idx] = high;
  out_lo[idx] = __float2half_rn(value - __half2float(high));
}

// ---------------------------------------------------------------------------
// Small-M fused decode + GEMV kernels
// ---------------------------------------------------------------------------

template <typename T, int ENV, int MAX_M>
__global__ __launch_bounds__(kTileJ) void cutlass_xv_kernel(
    const T* __restrict__ x,
    const uint8_t* __restrict__ signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t k,
    int64_t rank,
    int envelopes,
    float* __restrict__ partial,
    int split_k) {
  const int64_t j = static_cast<int64_t>(threadIdx.x) + blockIdx.x * kTileJ;
  if (j >= rank) return;
  const int split = blockIdx.y;
  const int64_t k_start = (k * split) / split_k;
  const int64_t k_end = (k * (split + 1)) / split_k;

  float rank_amp[ENV > 0 ? ENV : 1];
  if constexpr (ENV > 0) {
    const __half* rank_env = rank_envelopes + j * ENV;
#pragma unroll
    for (int e = 0; e < ENV; ++e) {
      rank_amp[e] = __half2float(rank_env[e]);
    }
  }

  float acc[MAX_M];
#pragma unroll
  for (int mm = 0; mm < MAX_M; ++mm) acc[mm] = 0.0f;

  for (int64_t kk = k_start; kk < k_end; ++kk) {
    float amplitude = 0.0f;
    if constexpr (ENV > 0) {
      const __half* row_env = row_envelopes + kk * ENV;
#pragma unroll
      for (int e = 0; e < ENV; ++e) {
        amplitude += __half2float(row_env[e]) * rank_amp[e];
      }
    } else {
      const __half* row_env = row_envelopes + kk * envelopes;
      const __half* rank_env = rank_envelopes + j * envelopes;
      for (int e = 0; e < envelopes; ++e) {
        amplitude += __half2float(row_env[e]) * __half2float(rank_env[e]);
      }
    }
    const int64_t bit = kk * rank + j;
    const uint8_t packed = signs[bit >> 3];
    const bool negative = ((packed >> (bit & 7)) & 1) != 0;
    const float value = negative ? -amplitude : amplitude;
#pragma unroll
    for (int mm = 0; mm < MAX_M; ++mm) {
      if (mm < m) {
        acc[mm] += to_float<T>(x[mm * k + kk]) * value;
      }
    }
  }

#pragma unroll
  for (int mm = 0; mm < MAX_M; ++mm) {
    if (mm < m) {
      partial[(static_cast<int64_t>(split) * m + mm) * rank + j] = acc[mm];
    }
  }
}

__global__ void cutlass_reduce_partials_kernel(
    const float* __restrict__ partial,
    float* __restrict__ out,
    int64_t m,
    int64_t rank,
    int split_k) {
  const int64_t total = m * rank;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t mm = idx / rank;
  const int64_t j = idx - mm * rank;
  float sum = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    sum += partial[(static_cast<int64_t>(s) * m + mm) * rank + j];
  }
  out[idx] = sum;
}

template <int ENV, int MAX_M>
__global__ __launch_bounds__(kZuThreads) void cutlass_zu_kernel(
    const float* __restrict__ z,
    const uint8_t* __restrict__ signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t n,
    int64_t rank,
    int envelopes,
    float* __restrict__ out_acc,
    bool accumulate) {
  const int64_t feature = blockIdx.x;
  if (feature >= n) return;

  float row_amp[ENV > 0 ? ENV : 1];
  if constexpr (ENV > 0) {
    const __half* row_env = row_envelopes + feature * ENV;
#pragma unroll
    for (int e = 0; e < ENV; ++e) {
      row_amp[e] = __half2float(row_env[e]);
    }
  }

  float acc[MAX_M];
#pragma unroll
  for (int mm = 0; mm < MAX_M; ++mm) acc[mm] = 0.0f;

  for (int64_t j = threadIdx.x; j < rank; j += kZuThreads) {
    float amplitude = 0.0f;
    if constexpr (ENV > 0) {
      const __half* rank_env = rank_envelopes + j * ENV;
#pragma unroll
      for (int e = 0; e < ENV; ++e) {
        amplitude += row_amp[e] * __half2float(rank_env[e]);
      }
    } else {
      const __half* row_env = row_envelopes + feature * envelopes;
      const __half* rank_env = rank_envelopes + j * envelopes;
      for (int e = 0; e < envelopes; ++e) {
        amplitude += __half2float(row_env[e]) * __half2float(rank_env[e]);
      }
    }
    const int64_t bit = feature * rank + j;
    const uint8_t packed = signs[bit >> 3];
    const bool negative = ((packed >> (bit & 7)) & 1) != 0;
    const float value = negative ? -amplitude : amplitude;
#pragma unroll
    for (int mm = 0; mm < MAX_M; ++mm) {
      if (mm < m) {
        acc[mm] += z[mm * rank + j] * value;
      }
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int mm = 0; mm < MAX_M; ++mm) {
      if (mm < m) {
        acc[mm] += __shfl_down_sync(0xffffffff, acc[mm], offset);
      }
    }
  }

  __shared__ float warp_sums[kZuWarps][MAX_M];
  if ((threadIdx.x & 31) == 0) {
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int mm = 0; mm < MAX_M; ++mm) {
      if (mm < m) {
        warp_sums[warp][mm] = acc[mm];
      }
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
#pragma unroll
    for (int mm = 0; mm < MAX_M; ++mm) {
      if (mm < m) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kZuWarps; ++w) {
          sum += warp_sums[w][mm];
        }
        const int64_t out_idx = mm * n + feature;
        out_acc[out_idx] = accumulate ? (out_acc[out_idx] + sum) : sum;
      }
    }
  }
}

template <typename T>
__global__ void cutlass_epilogue_kernel(
    const float* __restrict__ acc,
    const float* __restrict__ bias,
    const float* __restrict__ inv_scale,
    T* __restrict__ out,
    int64_t m,
    int64_t n) {
  const int64_t row = static_cast<int64_t>(blockIdx.z) * kGridYMax + blockIdx.y;
  const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) return;
  float value = acc[row * n + col];
  if (inv_scale != nullptr) value *= inv_scale[0];
  if (bias != nullptr) value += bias[col];
  out[row * n + col] = from_float<T>(value);
}

inline dim3 decode_grid(int64_t rows, int64_t cols) {
  const unsigned gx =
      static_cast<unsigned>((cols + kDecodeBlock - 1) / kDecodeBlock);
  const unsigned gy = static_cast<unsigned>(
      std::min<int64_t>(rows, kGridYMax));
  const unsigned gz = static_cast<unsigned>(
      (rows + kGridYMax - 1) / kGridYMax);
  return dim3(gx, gy, gz);
}

template <int ENV>
cudaError_t launch_decode_fp32_env(
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    float* out,
    cudaStream_t stream) {
  if (rows <= 0 || rank <= 0) return cudaSuccess;
  if (rank % 4 == 0) {
    const int64_t vectors = rank / 4;
    const unsigned gx = static_cast<unsigned>(
        (vectors + kDecodeBlock - 1) / kDecodeBlock);
    const unsigned gy = static_cast<unsigned>(
        std::min<int64_t>(rows, kGridYMax));
    const unsigned gz = static_cast<unsigned>(
        (rows + kGridYMax - 1) / kGridYMax);
    cutlass_decode_fp32_vec4_kernel<ENV><<<dim3(gx, gy, gz), kDecodeBlock, 0, stream>>>(
        signs, row_envelopes, rank_envelopes, rows, rank, envelopes, out);
  } else {
    const dim3 grid = decode_grid(rows, rank);
    cutlass_decode_fp32_scalar_kernel<ENV><<<grid, kDecodeBlock, 0, stream>>>(
        signs, row_envelopes, rank_envelopes, rows, rank, envelopes, out);
  }
  return cudaGetLastError();
}

template <int ENV>
cudaError_t launch_decode_pair_env(
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    __half* out_hi,
    __half* out_lo,
    cudaStream_t stream) {
  if (rows <= 0 || rank <= 0) return cudaSuccess;
  if (rank % 8 == 0) {
    const int64_t vectors = rank / 8;
    const unsigned gx = static_cast<unsigned>(
        (vectors + kDecodeVecBlock - 1) / kDecodeVecBlock);
    const unsigned gy = static_cast<unsigned>(
        std::min<int64_t>(rows, kGridYMax));
    const unsigned gz = static_cast<unsigned>(
        (rows + kGridYMax - 1) / kGridYMax);
    cutlass_decode_pair_vec8_kernel<ENV><<<dim3(gx, gy, gz), kDecodeVecBlock, 0, stream>>>(
        signs, row_envelopes, rank_envelopes, rows, rank, envelopes,
        out_hi, out_lo);
  } else {
    const dim3 grid = decode_grid(rows, rank);
    cutlass_decode_pair_scalar_kernel<ENV><<<grid, kDecodeBlock, 0, stream>>>(
        signs, row_envelopes, rank_envelopes, rows, rank, envelopes,
        out_hi, out_lo);
  }
  return cudaGetLastError();
}

cudaError_t launch_split_pair(
    const float* src,
    __half* out_hi,
    __half* out_lo,
    int64_t total,
    cudaStream_t stream) {
  if (total <= 0) return cudaSuccess;
  const unsigned blocks =
      static_cast<unsigned>((total + kDecodeBlock - 1) / kDecodeBlock);
  cutlass_split_pair_kernel<<<blocks, kDecodeBlock, 0, stream>>>(
      src, out_hi, out_lo, total);
  return cudaGetLastError();
}

template <typename T, int ENV, int MAX_M>
cudaError_t launch_xv_bucket(
    const T* x,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t k,
    int64_t rank,
    int envelopes,
    float* partial,
    int split_k,
    cudaStream_t stream) {
  const unsigned gx =
      static_cast<unsigned>((rank + kTileJ - 1) / kTileJ);
  const dim3 grid(gx, static_cast<unsigned>(split_k));
  cutlass_xv_kernel<T, ENV, MAX_M><<<grid, kTileJ, 0, stream>>>(
      x, signs, row_envelopes, rank_envelopes, m, k, rank, envelopes,
      partial, split_k);
  return cudaGetLastError();
}

template <typename T, int ENV>
cudaError_t launch_xv_env(
    const T* x,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t k,
    int64_t rank,
    int envelopes,
    float* partial,
    int split_k,
    cudaStream_t stream) {
  if (m <= 4) {
    return launch_xv_bucket<T, ENV, 4>(
        x, signs, row_envelopes, rank_envelopes, m, k, rank, envelopes,
        partial, split_k, stream);
  }
  if (m <= 8) {
    return launch_xv_bucket<T, ENV, 8>(
        x, signs, row_envelopes, rank_envelopes, m, k, rank, envelopes,
        partial, split_k, stream);
  }
  return cudaErrorInvalidValue;
}

template <typename T>
cudaError_t launch_xv_dtype(
    const T* x,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t k,
    int64_t rank,
    int envelopes,
    float* partial,
    int split_k,
    cudaStream_t stream) {
  switch (envelopes) {
    case 1:
      return launch_xv_env<T, 1>(
          x, signs, row_envelopes, rank_envelopes, m, k, rank, envelopes,
          partial, split_k, stream);
    case 2:
      return launch_xv_env<T, 2>(
          x, signs, row_envelopes, rank_envelopes, m, k, rank, envelopes,
          partial, split_k, stream);
    case 3:
      return launch_xv_env<T, 3>(
          x, signs, row_envelopes, rank_envelopes, m, k, rank, envelopes,
          partial, split_k, stream);
    case 4:
      return launch_xv_env<T, 4>(
          x, signs, row_envelopes, rank_envelopes, m, k, rank, envelopes,
          partial, split_k, stream);
    default:
      return launch_xv_env<T, 0>(
          x, signs, row_envelopes, rank_envelopes, m, k, rank, envelopes,
          partial, split_k, stream);
  }
}

template <int ENV, int MAX_M>
cudaError_t launch_zu_bucket(
    const float* z,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t n,
    int64_t rank,
    int envelopes,
    float* out_acc,
    bool accumulate,
    cudaStream_t stream) {
  const unsigned blocks = static_cast<unsigned>(n);
  cutlass_zu_kernel<ENV, MAX_M><<<blocks, kZuThreads, 0, stream>>>(
      z, signs, row_envelopes, rank_envelopes, m, n, rank, envelopes,
      out_acc, accumulate);
  return cudaGetLastError();
}

template <int ENV>
cudaError_t launch_zu_env(
    const float* z,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t n,
    int64_t rank,
    int envelopes,
    float* out_acc,
    bool accumulate,
    cudaStream_t stream) {
  if (m <= 4) {
    return launch_zu_bucket<ENV, 4>(
        z, signs, row_envelopes, rank_envelopes, m, n, rank, envelopes,
        out_acc, accumulate, stream);
  }
  if (m <= 8) {
    return launch_zu_bucket<ENV, 8>(
        z, signs, row_envelopes,
        rank_envelopes, m, n, rank, envelopes,
        out_acc, accumulate, stream);
  }
  return cudaErrorInvalidValue;
}

cudaError_t launch_zu_envs(
    const float* z,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t n,
    int64_t rank,
    int envelopes,
    float* out_acc,
    bool accumulate,
    cudaStream_t stream) {
  switch (envelopes) {
    case 1:
      return launch_zu_env<1>(
          z, signs, row_envelopes, rank_envelopes, m, n, rank, envelopes,
          out_acc, accumulate, stream);
    case 2:
      return launch_zu_env<2>(
          z, signs, row_envelopes, rank_envelopes, m, n, rank, envelopes,
          out_acc, accumulate, stream);
    case 3:
      return launch_zu_env<3>(
          z, signs, row_envelopes, rank_envelopes, m, n, rank, envelopes,
          out_acc, accumulate, stream);
    case 4:
      return launch_zu_env<4>(
          z, signs, row_envelopes, rank_envelopes, m, n, rank, envelopes,
          out_acc, accumulate, stream);
    default:
      return launch_zu_env<0>(
          z, signs, row_envelopes, rank_envelopes, m, n, rank, envelopes,
          out_acc, accumulate, stream);
  }
}

template <typename T>
cudaError_t launch_epilogue_typed(
    const float* acc,
    const float* bias,
    void* out,
    int64_t m,
    int64_t n,
    const float* inv_scale,
    cudaStream_t stream) {
  if (m <= 0 || n <= 0) return cudaSuccess;
  const dim3 grid = decode_grid(m, n);
  cutlass_epilogue_kernel<T><<<grid, kDecodeBlock, 0, stream>>>(
      acc, bias, inv_scale, reinterpret_cast<T*>(out), m, n);
  return cudaGetLastError();
}

}  // namespace

extern "C" {

cudaError_t mdbf_sm89_decode_fp32(
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    float* out,
    cudaStream_t stream) {
  if (rows <= 0 || rank <= 0) return cudaSuccess;
  if (envelopes <= 0) return cudaErrorInvalidValue;
  switch (envelopes) {
    case 1:
      return launch_decode_fp32_env<1>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes, out, stream);
    case 2:
      return launch_decode_fp32_env<2>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes, out, stream);
    case 3:
      return launch_decode_fp32_env<3>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes, out, stream);
    case 4:
      return launch_decode_fp32_env<4>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes, out, stream);
    default:
      return launch_decode_fp32_env<0>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes, out, stream);
  }
}

cudaError_t mdbf_sm89_decode_pair(
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    __half* out_hi,
    __half* out_lo,
    cudaStream_t stream) {
  if (rows <= 0 || rank <= 0) return cudaSuccess;
  if (envelopes <= 0) return cudaErrorInvalidValue;
  switch (envelopes) {
    case 1:
      return launch_decode_pair_env<1>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes,
          out_hi, out_lo, stream);
    case 2:
      return launch_decode_pair_env<2>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes,
          out_hi, out_lo, stream);
    case 3:
      return launch_decode_pair_env<3>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes,
          out_hi, out_lo, stream);
    case 4:
      return launch_decode_pair_env<4>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes,
          out_hi, out_lo, stream);
    default:
      return launch_decode_pair_env<0>(
          signs, row_envelopes, rank_envelopes, rows, rank, envelopes,
          out_hi, out_lo, stream);
  }
}

cudaError_t mdbf_sm89_split_pair(
    const float* src,
    __half* out_hi,
    __half* out_lo,
    int64_t total,
    cudaStream_t stream) {
  return launch_split_pair(src, out_hi, out_lo, total, stream);
}

cudaError_t mdbf_sm89_absmax(
    const float* src,
    float* out,
    int64_t total,
    cudaStream_t stream) {
  if (total <= 0) return cudaSuccess;
  cudaError_t status = cudaMemsetAsync(out, 0, sizeof(float), stream);
  if (status != cudaSuccess) return status;
  const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(
      (total + kDecodeBlock - 1) / kDecodeBlock, 65535));
  cutlass_absmax_kernel<<<blocks, kDecodeBlock, 0, stream>>>(src, out, total);
  return cudaGetLastError();
}

cudaError_t mdbf_sm89_split_pair_scaled(
    const float* src,
    const float* max_abs,
    __half* out_hi,
    __half* out_lo,
    float* scale_out,
    int64_t total,
    cudaStream_t stream) {
  if (total <= 0) return cudaSuccess;
  const unsigned blocks =
      static_cast<unsigned>((total + kDecodeBlock - 1) / kDecodeBlock);
  cutlass_split_pair_scaled_kernel<<<blocks, kDecodeBlock, 0, stream>>>(
      src, max_abs, out_hi, out_lo, scale_out, total, 32768.0f);
  return cudaGetLastError();
}

cudaError_t mdbf_sm89_gemv_xv(
    const void* x,
    int dtype,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t k,
    int64_t rank,
    int envelopes,
    float* partial,
    int split_k,
    cudaStream_t stream) {
  if (m <= 0 || rank <= 0) return cudaSuccess;
  if (m > kMaxSmallM || k <= 0 || split_k <= 0 || split_k > k || envelopes <= 0) {
    return cudaErrorInvalidValue;
  }
  switch (dtype) {
    case MDBF_SM89_DTYPE_F32:
      return launch_xv_dtype<float>(
          static_cast<const float*>(x), signs, row_envelopes, rank_envelopes,
          m, k, rank, envelopes, partial, split_k, stream);
    case MDBF_SM89_DTYPE_F16:
      return launch_xv_dtype<__half>(
          static_cast<const __half*>(x), signs, row_envelopes, rank_envelopes,
          m, k, rank, envelopes, partial, split_k, stream);
    case MDBF_SM89_DTYPE_BF16:
      return launch_xv_dtype<__nv_bfloat16>(
          static_cast<const __nv_bfloat16*>(x), signs, row_envelopes,
          rank_envelopes, m, k, rank, envelopes, partial, split_k, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

cudaError_t mdbf_sm89_reduce_partials(
    const float* partial,
    float* out,
    int64_t m,
    int64_t rank,
    int split_k,
    cudaStream_t stream) {
  if (m <= 0 || rank <= 0) return cudaSuccess;
  if (split_k <= 0) return cudaErrorInvalidValue;
  const int64_t total = m * rank;
  const unsigned blocks =
      static_cast<unsigned>((total + kDecodeBlock - 1) / kDecodeBlock);
  cutlass_reduce_partials_kernel<<<blocks, kDecodeBlock, 0, stream>>>(
      partial, out, m, rank, split_k);
  return cudaGetLastError();
}

cudaError_t mdbf_sm89_gemv_zu(
    const float* z,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t n,
    int64_t rank,
    int envelopes,
    float* out_acc,
    bool accumulate,
    cudaStream_t stream) {
  if (m <= 0 || n <= 0) return cudaSuccess;
  if (m > kMaxSmallM || envelopes <= 0) return cudaErrorInvalidValue;
  return launch_zu_envs(
      z, signs, row_envelopes, rank_envelopes, m, n, rank, envelopes,
      out_acc, accumulate, stream);
}

cudaError_t mdbf_sm89_epilogue(
    const float* acc,
    const float* bias,
    void* out,
    int dtype,
    int64_t m,
    int64_t n,
    const float* inv_scale,
    cudaStream_t stream) {
  if (m <= 0 || n <= 0) return cudaSuccess;
  switch (dtype) {
    case MDBF_SM89_DTYPE_F32:
      return launch_epilogue_typed<float>(
          acc, bias, out, m, n, inv_scale, stream);
    case MDBF_SM89_DTYPE_F16:
      return launch_epilogue_typed<__half>(
          acc, bias, out, m, n, inv_scale, stream);
    case MDBF_SM89_DTYPE_BF16:
      return launch_epilogue_typed<__nv_bfloat16>(
          acc, bias, out, m, n, inv_scale, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

}  // extern "C"
