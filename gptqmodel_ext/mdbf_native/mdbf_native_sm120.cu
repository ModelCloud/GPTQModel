// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Hand-written SM120 CUDA kernels for MDBF v1 inference.
//
// Small batches use a fused decode-and-GEMV path so neither factor is
// materialized in global memory. Larger batches decode into per-call scratch
// and hand the dense products to cuBLAS; all scratch is released when the
// calling op returns.

#include "mdbf_native_sm120.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxFusedM = 16;

template <int FIXED_E>
struct EnvDot {
  __device__ static __forceinline__ float eval(const __half* row,
                                               const __half* rank, int) {
    float sum = 0.0f;
#pragma unroll
    for (int e = 0; e < FIXED_E; ++e) {
      sum = fmaf(__half2float(row[e]), __half2float(rank[e]), sum);
    }
    return sum;
  }
};

template <>
struct EnvDot<0> {
  __device__ static __forceinline__ float eval(const __half* row,
                                               const __half* rank,
                                               int envelopes) {
    float sum = 0.0f;
    for (int e = 0; e < envelopes; ++e) {
      sum = fmaf(__half2float(row[e]), __half2float(rank[e]), sum);
    }
    return sum;
  }
};

template <int FIXED_E>
__global__ void cutlass_decode_f32_kernel(const uint8_t* __restrict__ signs,
                                  const __half* __restrict__ row_env,
                                  const __half* __restrict__ rank_env,
                                  float* __restrict__ out, int64_t rows,
                                  int64_t rank, int envelopes) {
  const int64_t row = blockIdx.x;
  const int64_t col = (int64_t)blockIdx.y * blockDim.x + threadIdx.x;
  if (row >= rows || col >= rank) return;

  const int64_t idx = row * rank + col;
  const float amp =
      EnvDot<FIXED_E>::eval(row_env + row * envelopes,
                            rank_env + col * envelopes, envelopes);
  const uint8_t byte = signs[idx >> 3];
  const bool negative = ((byte >> (idx & 7)) & 1u) != 0u;
  out[idx] = negative ? -amp : amp;
}

template <int FIXED_E>
__global__ void cutlass_decode_pair_kernel(const uint8_t* __restrict__ signs,
                                   const __half* __restrict__ row_env,
                                   const __half* __restrict__ rank_env,
                                   __half* __restrict__ out, int64_t rows,
                                   int64_t rank, int envelopes) {
  const int64_t row = blockIdx.x;
  const int64_t col = (int64_t)blockIdx.y * blockDim.x + threadIdx.x;
  if (row >= rows || col >= rank) return;

  const int64_t idx = row * rank + col;
  const float amp =
      EnvDot<FIXED_E>::eval(row_env + row * envelopes,
                            rank_env + col * envelopes, envelopes);
  const uint8_t byte = signs[idx >> 3];
  const bool negative = ((byte >> (idx & 7)) & 1u) != 0u;
  const float value = negative ? -amp : amp;
  const __half high = __float2half_rn(value);
  const __half low = __float2half_rn(value - __half2float(high));
  out[idx] = high;
  out[rows * rank + idx] = low;
}

// Vectorised E=2 decode: each thread handles four adjacent columns.  The
// eight rank envelopes arrive as one coalesced 16-byte load, and the row
// envelopes are loaded once for the four outputs.  Callers only select this
// kernel when rank is divisible by four, which makes the sign nibble and
// float4 store bounds trivial.
__global__ void cutlass_decode_f32_e2_vec4_kernel(
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env, float* __restrict__ out,
    int64_t rows, int64_t rank) {
  const int64_t row = blockIdx.x;
  const int64_t col = ((int64_t)blockIdx.y * blockDim.x + threadIdx.x) * 4;
  if (row >= rows || col >= rank) return;

  const __half2 row_pair =
      *reinterpret_cast<const __half2*>(row_env + row * 2);
  const float r0 = __half2float(__low2half(row_pair));
  const float r1 = __half2float(__high2half(row_pair));

  const uint4 packed =
      *reinterpret_cast<const uint4*>(rank_env + col * 2);
  const __half* h = reinterpret_cast<const __half*>(&packed);
  float values[4];
  values[0] = fmaf(r0, __half2float(h[0]), r1 * __half2float(h[1]));
  values[1] = fmaf(r0, __half2float(h[2]), r1 * __half2float(h[3]));
  values[2] = fmaf(r0, __half2float(h[4]), r1 * __half2float(h[5]));
  values[3] = fmaf(r0, __half2float(h[6]), r1 * __half2float(h[7]));

  const int64_t base = row * rank + col;
  const int64_t byte = base >> 3;
  const int shift = (int)(base & 7);
  const uint32_t lo = signs[byte];
  const uint32_t hi = shift > 4 ? signs[byte + 1] : 0u;
  const uint32_t bits = ((lo | (hi << 8)) >> shift) & 0xfu;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    values[q] = (bits & (1u << q)) ? -values[q] : values[q];
  }
  *reinterpret_cast<float4*>(out + base) =
      make_float4(values[0], values[1], values[2], values[3]);
}

__global__ void cutlass_decode_pair_e2_vec4_kernel(
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env, __half* __restrict__ out,
    int64_t rows, int64_t rank) {
  const int64_t row = blockIdx.x;
  const int64_t col = ((int64_t)blockIdx.y * blockDim.x + threadIdx.x) * 4;
  if (row >= rows || col >= rank) return;

  const __half2 row_pair =
      *reinterpret_cast<const __half2*>(row_env + row * 2);
  const float r0 = __half2float(__low2half(row_pair));
  const float r1 = __half2float(__high2half(row_pair));

  const uint4 packed =
      *reinterpret_cast<const uint4*>(rank_env + col * 2);
  const __half* h = reinterpret_cast<const __half*>(&packed);
  const int64_t base = row * rank + col;
  const int64_t byte = base >> 3;
  const int shift = (int)(base & 7);
  const uint32_t lo = signs[byte];
  const uint32_t hi = shift > 4 ? signs[byte + 1] : 0u;
  const uint32_t bits = ((lo | (hi << 8)) >> shift) & 0xfu;

  const int64_t plane = rows * rank;
  __half* high_out = out + base;
  __half* low_out = out + plane + base;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float value =
        fmaf(r0, __half2float(h[2 * q]), r1 * __half2float(h[2 * q + 1]));
    if (bits & (1u << q)) value = -value;
    const __half high = __float2half_rn(value);
    const __half low = __float2half_rn(value - __half2float(high));
    high_out[q] = high;
    low_out[q] = low;
  }
}

__global__ void cutlass_split_pair_kernel(const float* __restrict__ in,
                                  __half* __restrict__ out, int64_t total) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const float value = in[idx];
  const __half high = __float2half_rn(value);
  const __half low = __float2half_rn(value - __half2float(high));
  out[idx] = high;
  out[total + idx] = low;
}

__global__ void cutlass_absmax_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int64_t total) {
  __shared__ float smem[kThreads];
  const int tid = static_cast<int>(threadIdx.x);
  float local = 0.0f;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
       idx < total; idx += stride) {
    local = fmaxf(local, fabsf(in[idx]));
  }
  smem[tid] = local;
  __syncthreads();
  for (int step = kThreads / 2; step > 0; step >>= 1) {
    if (tid < step) {
      smem[tid] = fmaxf(smem[tid], smem[tid + step]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicMax(reinterpret_cast<unsigned int*>(out), __float_as_uint(smem[0]));
  }
}

__global__ void cutlass_split_pair_scaled_kernel(
    const float* __restrict__ in,
    const float* __restrict__ max_abs,
    __half* __restrict__ out,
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
  const float value = in[idx] * scale;
  const __half high = __float2half_rn(value);
  out[idx] = high;
  out[total + idx] = __float2half_rn(value - __half2float(high));
}

// Fused path stage 1: p[m, j] = sum_k x[m, k] * V[k, j].
// Eight adjacent columns share one sign byte. Each block handles a tile of
// eight columns and 32 K lanes, which keeps sign reads coalesced and avoids
// materializing V in global memory.
template <int FIXED_E, int M_TILE>
__global__ __launch_bounds__(kThreads) void cutlass_fused_v_kernel(
    const float* __restrict__ x, const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env, float* __restrict__ p, int m, int k,
    int rank, int envelopes) {
  constexpr int J_TILE = 8;
  constexpr int K_LANES = 32;

  const int j_local = threadIdx.x % J_TILE;
  const int k_lane = threadIdx.x / J_TILE;
  const int64_t j = (int64_t)blockIdx.x * J_TILE + j_local;

  float acc[M_TILE];
#pragma unroll
  for (int mm = 0; mm < M_TILE; ++mm) acc[mm] = 0.0f;

  if (j < rank) {
    const __half* rank_ptr = rank_env + j * envelopes;
    float rank_vals[FIXED_E > 0 ? FIXED_E : 1];
    if (FIXED_E > 1) {
#pragma unroll
      for (int e = 0; e < FIXED_E; ++e) {
        rank_vals[e] = __half2float(rank_ptr[e]);
      }
    } else if (FIXED_E == 1) {
      rank_vals[0] = __half2float(rank_ptr[0]);
    }
    for (int64_t kk = k_lane; kk < k; kk += K_LANES) {
      const __half* row_ptr = row_env + kk * envelopes;
      float amp;
      if (FIXED_E > 1) {
        amp = 0.0f;
#pragma unroll
        for (int e = 0; e < FIXED_E; ++e) {
          amp = fmaf(__half2float(row_ptr[e]), rank_vals[e], amp);
        }
      } else if (FIXED_E == 1) {
        amp = __half2float(row_ptr[0]) * rank_vals[0];
      } else {
        amp = EnvDot<0>::eval(row_ptr, rank_ptr, envelopes);
      }
      const int64_t idx = kk * rank + j;
      const uint8_t byte = signs[idx >> 3];
      const bool negative = ((byte >> (idx & 7)) & 1u) != 0u;
      const float value = negative ? -amp : amp;
#pragma unroll
      for (int mm = 0; mm < M_TILE; ++mm) {
        if (mm < m) {
          acc[mm] = fmaf(x[(int64_t)mm * k + kk], value, acc[mm]);
        }
      }
    }
  }

  // Store K lanes contiguously so the reduction below reads consecutive
  // banks instead of hitting a 32-way bank conflict.
  __shared__ float smem[J_TILE][M_TILE][K_LANES];
#pragma unroll
  for (int mm = 0; mm < M_TILE; ++mm) {
    smem[j_local][mm][k_lane] = acc[mm];
  }
  __syncthreads();

  if (k_lane == 0 && j < rank) {
#pragma unroll
    for (int mm = 0; mm < M_TILE; ++mm) {
      if (mm < m) {
        float sum = 0.0f;
#pragma unroll
        for (int lane = 0; lane < K_LANES; ++lane) {
          sum += smem[j_local][mm][lane];
        }
        p[(int64_t)mm * rank + j] = sum;
      }
    }
  }
}

// Fused path stage 2: acc[m, i] += sum_j p[m, j] * U[i, j].
// One warp owns one output row and its 32 lanes walk consecutive rank columns,
// so sign bytes are read coalesced across each warp.
template <int FIXED_E, int M_TILE>
__global__ __launch_bounds__(kThreads) void cutlass_fused_u_kernel(
    const float* __restrict__ p, const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env, float* __restrict__ acc_out,
    int m, int n, int rank, int envelopes) {
  constexpr int I_TILE = 8;
  constexpr int J_LANES = 32;

  const int i_local = threadIdx.x >> 5;
  const int j_lane = threadIdx.x & 31;
  const int64_t i = (int64_t)blockIdx.x * I_TILE + i_local;
  if (i >= n) return;

  float acc[M_TILE];
#pragma unroll
  for (int mm = 0; mm < M_TILE; ++mm) acc[mm] = 0.0f;

  const __half* row_ptr = row_env + i * envelopes;
  float row_vals[FIXED_E > 0 ? FIXED_E : 1];
  if (FIXED_E > 1) {
#pragma unroll
    for (int e = 0; e < FIXED_E; ++e) {
      row_vals[e] = __half2float(row_ptr[e]);
    }
  } else if (FIXED_E == 1) {
    row_vals[0] = __half2float(row_ptr[0]);
  }
  for (int64_t j = j_lane; j < rank; j += J_LANES) {
    const __half* rank_ptr = rank_env + j * envelopes;
    float amp;
    if (FIXED_E > 1) {
      amp = 0.0f;
#pragma unroll
      for (int e = 0; e < FIXED_E; ++e) {
        amp = fmaf(row_vals[e], __half2float(rank_ptr[e]), amp);
      }
    } else if (FIXED_E == 1) {
      amp = row_vals[0] * __half2float(rank_ptr[0]);
    } else {
      amp = EnvDot<0>::eval(row_ptr, rank_ptr, envelopes);
    }
    const int64_t idx = i * rank + j;
    const uint8_t byte = signs[idx >> 3];
    const bool negative = ((byte >> (idx & 7)) & 1u) != 0u;
    const float value = negative ? -amp : amp;
#pragma unroll
    for (int mm = 0; mm < M_TILE; ++mm) {
      if (mm < m) {
        acc[mm] = fmaf(p[(int64_t)mm * rank + j], value, acc[mm]);
      }
    }
  }

#pragma unroll
  for (int mm = 0; mm < M_TILE; ++mm) {
    if (mm < m) {
      float sum = acc[mm];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
      }
      if (j_lane == 0) {
        acc_out[(int64_t)mm * n + i] += sum;
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ T cast_output(float value);
template <>
__device__ __forceinline__ float cast_output<float>(float value) {
  return value;
}
template <>
__device__ __forceinline__ __half cast_output<__half>(float value) {
  return __float2half_rn(value);
}
template <>
__device__ __forceinline__ __nv_bfloat16 cast_output<__nv_bfloat16>(float value) {
  return __float2bfloat16_rn(value);
}

template <typename T>
__global__ void cutlass_epilogue_kernel(const float* __restrict__ acc,
                                const float* __restrict__ bias,
                                const float* __restrict__ inv_scale,
                                T* __restrict__ out, int64_t m, int64_t n) {
  const int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= n) return;
  const float b = bias != nullptr ? bias[col] : 0.0f;
  for (int64_t row = blockIdx.y; row < m; row += gridDim.y) {
    float value = acc[row * n + col];
    if (inv_scale != nullptr) value *= inv_scale[0];
    out[row * n + col] = cast_output<T>(value + b);
  }
}

__global__ void cutlass_fill_zero_kernel(float* __restrict__ ptr, int64_t total) {
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    ptr[i] = 0.0f;
  }
}

}  // namespace

namespace {

template <int FIXED_E>
cudaError_t launch_decode_f32(const uint8_t* signs, const __half* row_env,
                              const __half* rank_env, float* out, int64_t rows,
                              int64_t rank, int64_t envelopes,
                              cudaStream_t stream) {
  if constexpr (FIXED_E == 2) {
    if ((rank & 3) == 0) {
      const int64_t per_block = kThreads * 4;
      const dim3 grid((unsigned)rows,
                      (unsigned)((rank + per_block - 1) / per_block));
      cutlass_decode_f32_e2_vec4_kernel<<<grid, kThreads, 0, stream>>>(
          signs, row_env, rank_env, out, rows, rank);
      return cudaSuccess;
    }
  }
  const dim3 grid((unsigned)rows,
                  (unsigned)((rank + kThreads - 1) / kThreads));
  cutlass_decode_f32_kernel<FIXED_E><<<grid, kThreads, 0, stream>>>(
      signs, row_env, rank_env, out, rows, rank, (int)envelopes);
  return cudaSuccess;
}

template <int FIXED_E>
cudaError_t launch_decode_pair(const uint8_t* signs, const __half* row_env,
                               const __half* rank_env, __half* out,
                               int64_t rows, int64_t rank, int64_t envelopes,
                               cudaStream_t stream) {
  if constexpr (FIXED_E == 2) {
    if ((rank & 3) == 0) {
      const int64_t per_block = kThreads * 4;
      const dim3 grid((unsigned)rows,
                      (unsigned)((rank + per_block - 1) / per_block));
      cutlass_decode_pair_e2_vec4_kernel<<<grid, kThreads, 0, stream>>>(
          signs, row_env, rank_env, out, rows, rank);
      return cudaSuccess;
    }
  }
  const dim3 grid((unsigned)rows,
                  (unsigned)((rank + kThreads - 1) / kThreads));
  cutlass_decode_pair_kernel<FIXED_E><<<grid, kThreads, 0, stream>>>(
      signs, row_env, rank_env, out, rows, rank, (int)envelopes);
  return cudaSuccess;
}

template <int FIXED_E, int M_TILE>
cudaError_t launch_fused_impl(const float* x, const uint8_t* u_signs,
                              const __half* u_row, const __half* u_rank,
                              const uint8_t* v_signs, const __half* v_row,
                              const __half* v_rank, float* p_scratch,
                              float* acc, int64_t m, int64_t n, int64_t k,
                              int64_t rank, int64_t envelopes,
                              cudaStream_t stream) {
  const dim3 v_grid((unsigned)((rank + 7) / 8));
  cutlass_fused_v_kernel<FIXED_E, M_TILE><<<v_grid, kThreads, 0, stream>>>(
      x, v_signs, v_row, v_rank, p_scratch, (int)m, (int)k, (int)rank,
      (int)envelopes);
  const dim3 u_grid((unsigned)((n + 7) / 8));
  cutlass_fused_u_kernel<FIXED_E, M_TILE><<<u_grid, kThreads, 0, stream>>>(
      p_scratch, u_signs, u_row, u_rank, acc, (int)m, (int)n, (int)rank,
      (int)envelopes);
  return cudaSuccess;
}

template <int M_TILE>
cudaError_t dispatch_fused_e(const float* x, const uint8_t* u_signs,
                             const __half* u_row, const __half* u_rank,
                             const uint8_t* v_signs, const __half* v_row,
                             const __half* v_rank, float* p_scratch,
                             float* acc, int64_t m, int64_t n, int64_t k,
                             int64_t rank, int64_t envelopes,
                             cudaStream_t stream) {
  switch (envelopes) {
    case 1:
      return launch_fused_impl<1, M_TILE>(x, u_signs, u_row, u_rank, v_signs,
                                          v_row, v_rank, p_scratch, acc, m,
                                          n, k, rank, envelopes, stream);
    case 2:
      return launch_fused_impl<2, M_TILE>(x, u_signs, u_row, u_rank, v_signs,
                                          v_row, v_rank, p_scratch, acc, m,
                                          n, k, rank, envelopes, stream);
    case 3:
      return launch_fused_impl<3, M_TILE>(x, u_signs, u_row, u_rank, v_signs,
                                          v_row, v_rank, p_scratch, acc, m,
                                          n, k, rank, envelopes, stream);
    case 4:
      return launch_fused_impl<4, M_TILE>(x, u_signs, u_row, u_rank, v_signs,
                                          v_row, v_rank, p_scratch, acc, m,
                                          n, k, rank, envelopes, stream);
    default:
      return launch_fused_impl<0, M_TILE>(x, u_signs, u_row, u_rank, v_signs,
                                          v_row, v_rank, p_scratch, acc, m,
                                          n, k, rank, envelopes, stream);
  }
}

}  // namespace

cudaError_t mdbf_native_decode_f32(const uint8_t* signs,
                                   const __half* row_envelopes,
                                   const __half* rank_envelopes, float* out,
                                   int64_t rows, int64_t rank,
                                   int64_t envelopes, cudaStream_t stream) {
  if (rows <= 0 || rank <= 0) return cudaSuccess;
  if (envelopes <= 0) return cudaErrorInvalidValue;
  if (rank > (int64_t)65535 * kThreads) return cudaErrorInvalidValue;
  switch (envelopes) {
    case 1:
      return launch_decode_f32<1>(signs, row_envelopes, rank_envelopes, out,
                                  rows, rank, envelopes, stream);
    case 2:
      return launch_decode_f32<2>(signs, row_envelopes, rank_envelopes, out,
                                  rows, rank, envelopes, stream);
    case 3:
      return launch_decode_f32<3>(signs, row_envelopes, rank_envelopes, out,
                                  rows, rank, envelopes, stream);
    case 4:
      return launch_decode_f32<4>(signs, row_envelopes, rank_envelopes, out,
                                  rows, rank, envelopes, stream);
    default:
      return launch_decode_f32<0>(signs, row_envelopes, rank_envelopes, out,
                                  rows, rank, envelopes, stream);
  }
}

cudaError_t mdbf_native_decode_pair(const uint8_t* signs,
                                    const __half* row_envelopes,
                                    const __half* rank_envelopes, __half* out,
                                    int64_t rows, int64_t rank,
                                    int64_t envelopes, cudaStream_t stream) {
  if (rows <= 0 || rank <= 0) return cudaSuccess;
  if (envelopes <= 0) return cudaErrorInvalidValue;
  if (rank > (int64_t)65535 * kThreads) return cudaErrorInvalidValue;
  switch (envelopes) {
    case 1:
      return launch_decode_pair<1>(signs, row_envelopes, rank_envelopes, out,
                                   rows, rank, envelopes, stream);
    case 2:
      return launch_decode_pair<2>(signs, row_envelopes, rank_envelopes, out,
                                   rows, rank, envelopes, stream);
    case 3:
      return launch_decode_pair<3>(signs, row_envelopes, rank_envelopes, out,
                                   rows, rank, envelopes, stream);
    case 4:
      return launch_decode_pair<4>(signs, row_envelopes, rank_envelopes, out,
                                   rows, rank, envelopes, stream);
    default:
      return launch_decode_pair<0>(signs, row_envelopes, rank_envelopes, out,
                                   rows, rank, envelopes, stream);
  }
}

cudaError_t mdbf_native_split_pair(const float* in, __half* out, int64_t total,
                                   cudaStream_t stream) {
  if (total <= 0) return cudaSuccess;
  const int64_t blocks = (total + kThreads - 1) / kThreads;
  if (blocks > std::numeric_limits<unsigned>::max()) {
    return cudaErrorInvalidValue;
  }
  cutlass_split_pair_kernel<<<(unsigned)blocks, kThreads, 0, stream>>>(in, out, total);
  return cudaSuccess;
}

cudaError_t mdbf_native_absmax(const float* in, float* out, int64_t total,
                               cudaStream_t stream) {
  if (total <= 0) return cudaSuccess;
  cudaError_t status = cudaMemsetAsync(out, 0, sizeof(float), stream);
  if (status != cudaSuccess) return status;
  const int64_t blocks64 = (total + kThreads - 1) / kThreads;
  const unsigned blocks = (unsigned)std::min<int64_t>(blocks64, 65535);
  cutlass_absmax_kernel<<<blocks, kThreads, 0, stream>>>(in, out, total);
  return cudaGetLastError();
}

cudaError_t mdbf_native_split_pair_scaled(
    const float* in, const float* max_abs, __half* out, float* scale_out,
    int64_t total, cudaStream_t stream) {
  if (total <= 0) return cudaSuccess;
  const int64_t blocks = (total + kThreads - 1) / kThreads;
  if (blocks > std::numeric_limits<unsigned>::max()) {
    return cudaErrorInvalidValue;
  }
  cutlass_split_pair_scaled_kernel<<<(unsigned)blocks, kThreads, 0, stream>>>(
      in, max_abs, out, scale_out, total, 32768.0f);
  return cudaGetLastError();
}

cudaError_t mdbf_native_fused_path(
    const float* x, const uint8_t* u_signs, const __half* u_row,
    const __half* u_rank, const uint8_t* v_signs, const __half* v_row,
    const __half* v_rank, float* p_scratch, float* acc, int64_t m, int64_t n,
    int64_t k, int64_t rank, int64_t envelopes, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0 || rank <= 0) return cudaSuccess;
  if (m > kMaxFusedM || envelopes <= 0) return cudaErrorInvalidValue;
  if (m <= 1) {
    return dispatch_fused_e<1>(x, u_signs, u_row, u_rank, v_signs, v_row,
                               v_rank, p_scratch, acc, m, n, k, rank,
                               envelopes, stream);
  }
  if (m <= 4) {
    return dispatch_fused_e<4>(x, u_signs, u_row, u_rank, v_signs, v_row,
                               v_rank, p_scratch, acc, m, n, k, rank,
                               envelopes, stream);
  }
  if (m <= 8) {
    return dispatch_fused_e<8>(x, u_signs, u_row, u_rank, v_signs, v_row,
                               v_rank, p_scratch, acc, m, n, k, rank,
                               envelopes, stream);
  }
  return cudaErrorInvalidValue;
}

cudaError_t mdbf_native_fill_zero(float* ptr, int64_t total,
                                  cudaStream_t stream) {
  if (total <= 0) return cudaSuccess;
  const int64_t blocks64 = (total + kThreads - 1) / kThreads;
  const unsigned blocks =
      (unsigned)std::min<int64_t>(blocks64, 65535);
  cutlass_fill_zero_kernel<<<blocks, kThreads, 0, stream>>>(ptr, total);
  return cudaSuccess;
}

cudaError_t mdbf_epilogue(const float* acc, const float* bias, void* out,
                          int64_t m, int64_t n, int out_dtype,
                          const float* inv_scale,
                          cudaStream_t stream) {
  if (m <= 0 || n <= 0) return cudaSuccess;
  if (out_dtype < MDBF_NATIVE_F16 || out_dtype > MDBF_NATIVE_F32) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid((unsigned)((n + kThreads - 1) / kThreads),
                  (unsigned)std::min<int64_t>(m, 65535));
  switch (out_dtype) {
    case MDBF_NATIVE_F16:
      cutlass_epilogue_kernel<__half><<<grid, kThreads, 0, stream>>>(
          acc, bias, inv_scale, reinterpret_cast<__half*>(out), m, n);
      break;
    case MDBF_NATIVE_BF16:
      cutlass_epilogue_kernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(
          acc, bias, inv_scale, reinterpret_cast<__nv_bfloat16*>(out), m, n);
      break;
    default:
      cutlass_epilogue_kernel<float><<<grid, kThreads, 0, stream>>>(
          acc, bias, inv_scale, reinterpret_cast<float*>(out), m, n);
      break;
  }
  return cudaGetLastError();
}
