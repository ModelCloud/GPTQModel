// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// FITQ inference kernels (CUDA SM80+ and ROCm RDNA4 gfx1200/gfx1201, wave32).
// See docs/fitq.md#native-kernel-contract.
//
// Decoding follows FITQ FORMAT.md v1.0 §6 (https://github.com/Morrowmake/fitq,
// Copyright 2026 Morrowmake, CC BY 4.0). y = R_out^-1(W~ R_in(x)) + b, §7.2.
//
//   rotate_in : x -> x~ = had_b(sigma_in * x) (fp32) and per-block sums of x~
//   gemv      : M <= 8 tokens. Tiles are decoded in registers; fp32 FMA on
//               (q - floor(c)) * x~ per K-split.
//   mma       : 9 <= M <= 64 tokens. Tiles are decoded as exact integers and
//               multiplied on fp16 or bf16 tensor cores, matching x~.
//   dequant   : tiles -> W~ for FP32 GEMM, or exact integer codes for 16-bit GEMM.
//   finish    : sum K-splits, centre/scale epilogue, inverse output rotation,
//               bias, cast to the activation dtype

#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <cmath>
#include <cfloat>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <vector>

// Full wave32 mask: HIP's *_sync builtins take a 64-bit mask, CUDA's a 32-bit one.
#if defined(__HIP_PLATFORM_AMD__)
#define FITQ_FULL_MASK 0xffffffffull
#else
#define FITQ_FULL_MASK 0xffffffffu
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kTile = 16;
constexpr int kSteps = 64;   // steps per 256-value tile
constexpr int kMaxWords = 48;

__constant__ uint32_t kSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
__constant__ uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__constant__ uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct Code {
  int L;
  int kS;      // trellis bits per step (kS_c for split codes)
  int W;       // words per tile
  int Wc;      // trellis words per tile (== W for SyAv)
  int f_bits;
  int sc;
  int delta;
};

__device__ __forceinline__ float shfl_xor(float v, int m) {
  return __shfl_xor_sync(FITQ_FULL_MASK, v, m, kWarp);
}

__device__ __forceinline__ bool block_any(bool pred) {
  if (blockDim.x <= kWarp) return __any_sync(FITQ_FULL_MASK, pred) != 0;
  return __syncthreads_or(pred) != 0;
}

__device__ __forceinline__ void warp_sync() {
#if !defined(__HIP_PLATFORM_AMD__)
  __syncwarp();
#endif
}

// L-bit tail-biting window ending before trellis bit `e` of a `words`-word ring (MSB-first).
__device__ __forceinline__ uint32_t window(const uint32_t* w, int words, int e, int L) {
  const int bits = words * 32;
  int s = e - L;
  if (s < 0) s += bits;
  const int i = s >> 5;
  const int j = (i + 1 == words) ? 0 : i + 1;
  const uint64_t pair = (static_cast<uint64_t>(w[i]) << 32) | w[j];
  const uint32_t top = static_cast<uint32_t>((pair << (s & 31)) >> 32);
  return L == 32 ? top : (top >> (32 - L));
}

__device__ __forceinline__ uint32_t fine_word(const uint32_t* wf, int t, int f_bits) {
  if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  if (f_bits == 4) return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  const int g = t >> 3, s = t & 7;
  const uint32_t u0 = wf[3 * g], u1 = wf[3 * g + 1], u2 = wf[3 * g + 2];
  switch (s) {
    case 0: return u0 & 0x07070707u;
    case 1: return (u0 >> 3) & 0x07070707u;
    case 2: return u1 & 0x07070707u;
    case 3: return (u1 >> 3) & 0x07070707u;
    case 4: return u2 & 0x07070707u;
    case 5: return (u2 >> 3) & 0x07070707u;
    case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
  }
}

// Value word of step t of one tile (four q bytes, byte 0 first). FAMILY: 0 SyAv, 1 Q2, 2 Q3.
template <int FAMILY>
__device__ __forceinline__ uint32_t step_word(const uint32_t* w, int t, const Code& c) {
  const uint32_t x = window(w, c.Wc, (t + 1) * c.kS, c.L);
  if (FAMILY == 0) {
    const uint32_t r1 = x * kSyAv[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
  }
  const uint32_t a = x * kK0[t & 3];
  uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  if (FAMILY == 2) cv += (x * kK1[t & 3]) & 0x0F0F0F0Fu;
  return static_cast<uint32_t>(c.sc) * cv + static_cast<uint32_t>(c.delta) * fine_word(w + c.Wc, t, c.f_bits);
}

// Exact u8 -> fp32 without I2F: 0x4B000000 | b is 2^23 + b.
__device__ __forceinline__ float byte_minus(uint32_t word, int v, float bias) {
  return __uint_as_float(0x4B000000u | ((word >> (8 * v)) & 255u)) - bias;
}


// Strides 1..4 run in registers and 8..128 through warp shuffles.
__device__ __forceinline__ void fwht8_warp(float* v, int chunk) {
#pragma unroll
  for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((i & h) == 0) {
        const float a = v[i], b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
    }
  }
  const int lane = threadIdx.x % kWarp;
  const int lane_span = min(chunk / 8, kWarp);
  for (int j = 1; j < lane_span; j <<= 1) {
    const bool upper = (lane & j) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = shfl_xor(v[i], j);
      v[i] = upper ? (o - v[i]) : (v[i] + o);
    }
  }
}

__device__ __forceinline__ void fwht8_stage(const float* v, float* smem) {
  float4* smem4 = reinterpret_cast<float4*>(smem);
  const int t = threadIdx.x;
  smem4[2 * t] = make_float4(v[0], v[1], v[2], v[3]);
  smem4[2 * t + 1] = make_float4(v[4], v[5], v[6], v[7]);
}

// Strides >= 256 consume the staged warp results after the CTA barrier.
__device__ __forceinline__ void fwht8_shared(float* v, float* smem, int chunk) {
  const int t = threadIdx.x;
  float4* smem4 = reinterpret_cast<float4*>(smem);
  const int H = chunk >> 3;
  const bool low = t < (H >> 1);
  // chunk == 512 has a single shared stage (h = 256); the thread still holds
  // its own values, so it only loads the partner's pair.
  if (chunk <= 16 * kWarp) {
    const int pt = t ^ 32;
    const float4 a = smem4[2 * pt];
    const float4 b = smem4[2 * pt + 1];
    if (low) {
      v[0] = v[0] + a.x; v[1] = v[1] + a.y; v[2] = v[2] + a.z; v[3] = v[3] + a.w;
      v[4] = v[4] + b.x; v[5] = v[5] + b.y; v[6] = v[6] + b.z; v[7] = v[7] + b.w;
    } else {
      v[0] = a.x - v[0]; v[1] = a.y - v[1]; v[2] = a.z - v[2]; v[3] = a.w - v[3];
      v[4] = b.x - v[4]; v[5] = b.y - v[5]; v[6] = b.z - v[6]; v[7] = b.w - v[7];
    }
    return;
  }
  const int p = 4 * t;
  for (int h = 8 * kWarp; h < chunk / 2; h <<= 1) {
    const int mask = h - 1;
    const int q = (((p & ~mask) << 1) | (p & mask)) >> 2;
    const float4 a = smem4[q];
    const float4 b = smem4[q + (h >> 2)];
    smem4[q] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    smem4[q + (h >> 2)] = make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
    __syncthreads();
  }
  // Final stride h = chunk / 2: each thread reads its own pair and its
  // partner's pair, then keeps the sum or difference in registers.
  const int own = 2 * t;
  const int partner = low ? own + H : own - H;
  const float4 o0 = smem4[own];
  const float4 o1 = smem4[own + 1];
  const float4 a = smem4[partner];
  const float4 b = smem4[partner + 1];
  if (low) {
    v[0] = o0.x + a.x; v[1] = o0.y + a.y; v[2] = o0.z + a.z; v[3] = o0.w + a.w;
    v[4] = o1.x + b.x; v[5] = o1.y + b.y; v[6] = o1.z + b.z; v[7] = o1.w + b.w;
  } else {
    v[0] = a.x - o0.x; v[1] = a.y - o0.y; v[2] = a.z - o0.z; v[3] = a.w - o0.w;
    v[4] = b.x - o1.x; v[5] = b.y - o1.y; v[6] = b.z - o1.z; v[7] = b.w - o1.w;
  }
}

// The unnormalized transform holds eight values per thread. Spare lanes
// carry zeros when the chunk occupies less than one warp.
__device__ __forceinline__ void fwht8(float* v, float* smem, int chunk) {
  fwht8_warp(v, chunk);
  if (chunk <= 8 * kWarp) return;
  fwht8_stage(v, smem);
  __syncthreads();
  fwht8_shared(v, smem, chunk);
}

template <typename T>
__device__ __forceinline__ float to_f32(T v) {
  return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float to_f32<at::BFloat16>(at::BFloat16 v) {
  return static_cast<float>(v);
}

// ---------------------------------------------------------------------------
// Input rotation: one CTA per (token, chunk). chunk == rot_in when rotating.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void cutlass_rotate_in_kernel(const T* __restrict__ x, const uint32_t* __restrict__ signs, float* __restrict__ xr,
                                 float* __restrict__ sum_parts, int K, int chunk, int rotate, float pre) {
  extern __shared__ __attribute__((aligned(16))) float buf[];
  const int m = blockIdx.y;
  const int base = blockIdx.x * chunk;
  const int t = threadIdx.x;
  const bool live = 8 * t < chunk;
  const T* xm = x + static_cast<size_t>(m) * K + base;
  float v[8];
  const uint32_t sbits = live ? (signs[(base + 8 * t) >> 5] >> ((base + 8 * t) & 31)) : 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = live ? to_f32(xm[8 * t + i]) : 0.f;
    if (rotate && ((sbits >> i) & 1u)) a = -a;
    v[i] = a;
  }
  if (rotate) fwht8(v, buf, chunk);
  float scale = rotate ? rsqrtf(static_cast<float>(chunk)) : 1.f;
  float local = 0.f;
  if (live) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] *= scale;
      local += v[i];
    }
  }
  if (rotate && block_any(!isfinite(local))) {
    // The unguarded butterfly overflowed. Re-run this chunk with an exact
    // power-of-two pre-scale; ordinary chunks never take this path.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float a = live ? to_f32(xm[8 * t + i]) : 0.f;
      if ((sbits >> i) & 1u) a = -a;
      v[i] = a * pre;
    }
    fwht8(v, buf, chunk);
    scale = rsqrtf(static_cast<float>(chunk)) * static_cast<float>(chunk);
    local = 0.f;
    if (live) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] *= scale;
        local += v[i];
      }
    }
  }
  if (live) {
    float4* out = reinterpret_cast<float4*>(xr + static_cast<size_t>(m) * K + base + 8 * t);
    out[0] = make_float4(v[0], v[1], v[2], v[3]);
    out[1] = make_float4(v[4], v[5], v[6], v[7]);
  }
  __shared__ float red[4096 / 8 / kWarp];
  for (int off = kWarp / 2; off > 0; off >>= 1) local += shfl_xor(local, off);
  if ((t % kWarp) == 0) red[t / kWarp] = local;
  __syncthreads();
  if (t == 0) {
    float total = 0.f;
    for (int i = 0; i < static_cast<int>(blockDim.x) / kWarp; ++i) total += red[i];
    sum_parts[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = total;
  }
}

// ---------------------------------------------------------------------------
// GEMV: each warp owns one 16-row tile row and a K range. Lane l decodes steps
// 2l and 2l+1: row l/2, columns 8*(l&1) .. +7 of every tile.
// ---------------------------------------------------------------------------
template <int M, int FAMILY, int WARPS>
__global__ __launch_bounds__(WARPS* kWarp) void cutlass_gemv_kernel(const float* __restrict__ xr,
                                                            const uint32_t* __restrict__ streams,
                                                            float* __restrict__ partial, int N, int K, Code c,
                                                            float centre_int, int tiles_per_split) {
  __shared__ uint32_t sw[WARPS][kMaxWords];
  extern __shared__ float xs[];   // [M][tiles_per_split * 16] slice of x~ shared by the block's warps
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int tile_row = blockIdx.x * WARPS + warp;
  const int tiles_k = K / kTile;
  const int t0 = blockIdx.y * tiles_per_split;
  const int t1 = min(tiles_k, t0 + tiles_per_split);
  const int span = (t1 - t0) * kTile;
  const int stride = tiles_per_split * kTile;
  for (int i = threadIdx.x; i < M * span / 4; i += blockDim.x) {
    const int m = (4 * i) / span, col = (4 * i) % span;
    reinterpret_cast<float4*>(xs + m * stride)[col / 4] =
        (reinterpret_cast<const float4*>(xr + static_cast<size_t>(m) * K + t0 * kTile))[col / 4];
  }
  __syncthreads();
  if (tile_row >= N / kTile) return;
  const uint32_t* base = streams + static_cast<size_t>(tile_row) * tiles_k * c.W;
  const int half = lane & 1;
  const float bias = 8388608.f + centre_int;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  // Register prefetch of the next tile's words (W <= 48 -> two per lane).
  uint32_t n0 = 0, n1 = 0;
  if (t0 < t1) {
    const uint32_t* p = base + static_cast<size_t>(t0) * c.W;
    if (lane < c.W) n0 = p[lane];
    if (lane + kWarp < c.W) n1 = p[lane + kWarp];
  }
  for (int tj = t0; tj < t1; ++tj) {
    warp_sync();
    if (lane < c.W) sw[warp][lane] = n0;
    if (lane + kWarp < c.W) sw[warp][lane + kWarp] = n1;
    warp_sync();
    if (tj + 1 < t1) {
      const uint32_t* p = base + static_cast<size_t>(tj + 1) * c.W;
      if (lane < c.W) n0 = p[lane];
      if (lane + kWarp < c.W) n1 = p[lane + kWarp];
    }
    const uint32_t ra = step_word<FAMILY>(sw[warp], 2 * lane, c);
    const uint32_t rb = step_word<FAMILY>(sw[warp], 2 * lane + 1, c);
    float q[8];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      q[v] = byte_minus(ra, v, bias);
      q[4 + v] = byte_minus(rb, v, bias);
    }
    const int col = (tj - t0) * kTile + 8 * half;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float4* xp = reinterpret_cast<const float4*>(xs + m * stride + col);
      const float4 a = xp[0];
      const float4 b = xp[1];
      float s = acc[m];
      s = fmaf(q[0], a.x, s);
      s = fmaf(q[1], a.y, s);
      s = fmaf(q[2], a.z, s);
      s = fmaf(q[3], a.w, s);
      s = fmaf(q[4], b.x, s);
      s = fmaf(q[5], b.y, s);
      s = fmaf(q[6], b.z, s);
      s = fmaf(q[7], b.w, s);
      acc[m] = s;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] += shfl_xor(acc[m], 1);
  if (half == 0) {
    const int row = tile_row * kTile + (lane >> 1);
#pragma unroll
    for (int m = 0; m < M; ++m) partial[(static_cast<size_t>(blockIdx.y) * M + m) * N + row] = acc[m];
  }
}

// ---------------------------------------------------------------------------
// Dequant: one thread per step; writes W~ = (q - c) * unit * s_row or q - floor(c) in T.
// ---------------------------------------------------------------------------
constexpr int kDequantTiles = 8;   // tiles of one tile row per block -> 256 B contiguous row writes

template <int FAMILY, typename T>
__global__ __launch_bounds__(kDequantTiles * kSteps) void cutlass_dequant_kernel(
    const uint32_t* __restrict__ streams, const __half* __restrict__ s_row, T* __restrict__ out, int N, int K,
    Code c, float centre, float unit) {
  // Odd row stride spreads the eight concurrent tile streams across distinct
  // banks; kMaxWords (48) is a multiple of 16 and collided 4-way.
  __shared__ uint32_t sw[kDequantTiles][kMaxWords + 1];
  const int tiles_k = K / kTile;
  const int tile_row = blockIdx.y;
  const int tile_col0 = blockIdx.x * kDequantTiles;
  const int n_tiles = min(kDequantTiles, tiles_k - tile_col0);
  const uint32_t* base = streams + (static_cast<size_t>(tile_row) * tiles_k + tile_col0) * c.W;
  for (int i = threadIdx.x; i < n_tiles * c.W; i += blockDim.x) sw[i / c.W][i % c.W] = base[i];
  __syncthreads();
  // Thread i: row r = i / (4*T) of the 16-row band, step-in-row g = i % (4*T).
  const int per_row = 4 * kDequantTiles;
  const int r = threadIdx.x / per_row;
  const int g = threadIdx.x % per_row;
  const int tile = g / 4;
  if (tile >= n_tiles) return;
  const int t = r * 4 + (g & 3);
  const uint32_t word = step_word<FAMILY>(sw[tile], t, c);
  const int row = tile_row * kTile + r;
  const int col = (tile_col0 + tile) * kTile + 4 * (g & 3);
  const float s = s_row != nullptr ? __half2float(s_row[row]) : 1.f;
  T v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float q = static_cast<float>((word >> (8 * i)) & 255u);
    v[i] = static_cast<T>(((q - centre) * unit) * s);
  }
  if constexpr (sizeof(T) == 4) {
    *reinterpret_cast<float4*>(out + static_cast<size_t>(row) * K + col) = *reinterpret_cast<const float4*>(v);
  } else {
    *reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * K + col) = *reinterpret_cast<const uint2*>(v);
  }
}

constexpr uint8_t kRepairSubnormal = 1;
constexpr uint8_t kRepairNonfinite = 2;

// Leave subnormal terms out of the narrow projection and record their indices
// for the FP32 epilogue. Nonfinite operands require a full packed recovery.
template <typename T>
__global__ void cutlass_narrow_rotated_kernel(const float* __restrict__ xr, T* __restrict__ narrowed,
                                      uint8_t* __restrict__ repair_rows, uint32_t* __restrict__ subnormal_masks,
                                      int K, int mask_words, int summary_words) {
  const int m = blockIdx.x;
  const float* src = xr + static_cast<size_t>(m) * K;
  T* dst = narrowed + static_cast<size_t>(m) * K;
  uint32_t* masks = subnormal_masks + static_cast<size_t>(m) * (mask_words + summary_words);
  constexpr float min_normal = std::is_same_v<T, at::Half> ? 0x1p-14f : 0x1p-126f;
  const int lane = threadIdx.x % kWarp;
  bool has_subnormal = false;
  bool has_nonfinite = false;
  for (int word = threadIdx.x / kWarp; word < mask_words; word += blockDim.x / kWarp) {
    const int k = word * kWarp + lane;
    const float v = k < K ? src[k] : 0.f;
    const bool subnormal = v != 0.f && fabsf(v) < min_normal;
    const T narrowed_v = static_cast<T>(subnormal ? 0.f : v);
    if (k < K) dst[k] = narrowed_v;
    const auto mask = __ballot_sync(FITQ_FULL_MASK, subnormal);
    if (lane == 0) masks[word] = static_cast<uint32_t>(mask);
    has_subnormal |= mask != 0;
    has_nonfinite |= !isfinite(static_cast<float>(narrowed_v));
  }
  const bool any_subnormal = __syncthreads_or(has_subnormal);
  const bool any_nonfinite = __syncthreads_or(has_nonfinite);
  if (any_subnormal && !any_nonfinite) {
    // One summary bit per mask word lets the epilogue skip normal-only spans.
    for (int group = threadIdx.x / kWarp; group < summary_words; group += blockDim.x / kWarp) {
      const int word = group * kWarp + lane;
      const auto summary = __ballot_sync(FITQ_FULL_MASK, word < mask_words && masks[word] != 0);
      if (lane == 0) masks[mask_words + group] = static_cast<uint32_t>(summary);
    }
  }
  if (threadIdx.x == 0) {
    repair_rows[m] = (any_subnormal ? kRepairSubnormal : 0) | (any_nonfinite ? kRepairNonfinite : 0);
  }
}

// ---------------------------------------------------------------------------
// MMA: fused tile decode + tensor-core GEMM for M > gemv_max tokens.
// Each warp owns one 16-row tile row; it decodes a tile once into shared memory
// as exact integers (q - floor(c)) and multiplies it with MT token tiles of
// x~ in the activation dtype. Output is the raw partial sum consumed by
// finish_kernel(raw=1).
//   NVIDIA SM80+: mma.sync.m16n8k16 (token tile 8)
//   RDNA4:        v_wmma_f32_16x16x16_f16/bf16 wave32 (token tile 16)
// ---------------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__)
constexpr int kTokTile = 16;
#else
constexpr int kTokTile = 8;
#endif
constexpr int kMmaWarps = 4;
constexpr int kMmaTiles = 8;   // token tiles per warp sharing one decoded weight tile
constexpr int kMmaTokens = kMmaTiles * kTokTile;

template <bool F16>
__device__ __forceinline__ uint32_t pair_exact(float lo, float hi) {
  if constexpr (F16) {
    // lo/hi are small integers: fp16 represents them exactly.
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
  } else {
    // lo/hi are small integers: the top 16 bits of their fp32 encoding are their exact bf16.
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
  }
}

template <int FAMILY, int MT, bool F16>
__global__ __launch_bounds__(kMmaWarps* kWarp) void cutlass_mma_kernel(const uint16_t* __restrict__ xb,
                                                               const uint32_t* __restrict__ streams,
                                                               float* __restrict__ partial, int N, int K, int M,
                                                               Code c, float centre_int, int tiles_per_split) {
  __shared__ uint32_t sw[kMmaWarps][kMaxWords];
  __shared__ __align__(16) uint16_t wt[kMmaWarps][kTile][kTile];
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int tile_row = blockIdx.x * kMmaWarps + warp;
  if (tile_row >= N / kTile) return;
  const int tiles_k = K / kTile;
  const int t0 = blockIdx.z * tiles_per_split;
  const int t1 = min(tiles_k, t0 + tiles_per_split);
  const int m_base = blockIdx.y * MT * kTokTile;
  const uint32_t* base = streams + static_cast<size_t>(tile_row) * tiles_k * c.W;

#if defined(__HIP_PLATFORM_AMD__)
#if defined(__gfx1200__) || defined(__gfx1201__)
  using Float8 = float __attribute__((ext_vector_type(8)));
  using Short8 = short __attribute__((ext_vector_type(8)));
  Float8 acc[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) acc[i] = Float8{};
  const int col = lane & 15;
  const int half = (lane >> 4) * 8;
#endif
#else
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  const int g = lane >> 2, tq = lane & 3;
#endif

  for (int tj = t0; tj < t1; ++tj) {
    const uint32_t* p = base + static_cast<size_t>(tj) * c.W;
    warp_sync();
    if (lane < c.W) sw[warp][lane] = p[lane];
    if (lane + kWarp < c.W) sw[warp][lane + kWarp] = p[lane + kWarp];
    warp_sync();
    {
      // Lane l decodes steps 2l, 2l+1: row l/2, columns 8*(l&1) .. +7.
      const uint32_t ra = step_word<FAMILY>(sw[warp], 2 * lane, c);
      const uint32_t rb = step_word<FAMILY>(sw[warp], 2 * lane + 1, c);
      uint4 packed;
      packed.x = pair_exact<F16>(static_cast<float>(ra & 255u) - centre_int,
                                 static_cast<float>((ra >> 8) & 255u) - centre_int);
      packed.y = pair_exact<F16>(static_cast<float>((ra >> 16) & 255u) - centre_int,
                                 static_cast<float>(ra >> 24) - centre_int);
      packed.z = pair_exact<F16>(static_cast<float>(rb & 255u) - centre_int,
                                 static_cast<float>((rb >> 8) & 255u) - centre_int);
      packed.w = pair_exact<F16>(static_cast<float>((rb >> 16) & 255u) - centre_int,
                                 static_cast<float>(rb >> 24) - centre_int);
      // Swizzle the 8-element (16-byte) column chunks by bit 2 of the row so
      // the MMA fragment loads from rows g and g + 4 land on disjoint banks
      // while each 16-byte store phase still covers all 32 banks once.
      const int wt_row = lane >> 1;
      const int wt_chunk = (lane & 1) ^ ((wt_row >> 2) & 1);
      *reinterpret_cast<uint4*>(&wt[warp][wt_row][8 * wt_chunk]) = packed;
    }
    warp_sync();
    const int kc = tj * kTile;
#if defined(__HIP_PLATFORM_AMD__)
#if defined(__gfx1200__) || defined(__gfx1201__)
    const Short8 a = *reinterpret_cast<const Short8*>(
        &wt[warp][col][half ^ (((col >> 2) & 1) << 3)]);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int m = m_base + mt * kTokTile + col;
      Short8 b{};
      if (m < M) b = *reinterpret_cast<const Short8*>(xb + static_cast<size_t>(m) * K + kc + half);
      if (m_base + mt * kTokTile < M) {
        if constexpr (F16) {
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[mt]);
        } else {
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc[mt]);
        }
      }
    }
#endif
#else
    const int wt_swz = ((g >> 2) & 1) * 8;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&wt[warp][g][wt_swz + 2 * tq]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&wt[warp][g + 8][wt_swz + 2 * tq]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&wt[warp][g][(wt_swz ^ 8) + 2 * tq]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&wt[warp][g + 8][(wt_swz ^ 8) + 2 * tq]);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int m = m_base + mt * kTokTile + g;
      uint32_t b0 = 0, b1 = 0;
      if (m < M) {
        const uint16_t* xp = xb + static_cast<size_t>(m) * K + kc + 2 * tq;
        b0 = *reinterpret_cast<const uint32_t*>(xp);
        b1 = *reinterpret_cast<const uint32_t*>(xp + 8);
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      // mma.sync is warp-convergent: only skip a whole token tile, never the
      // lanes of a partially valid one (their B fragments are zero above).
      if (m_base + mt * kTokTile < M) {
        if constexpr (F16) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
              "{%0,%1,%2,%3};"
              : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        } else {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
              "{%0,%1,%2,%3};"
              : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
#endif
    }
#endif
  }

  float* out = partial + static_cast<size_t>(blockIdx.z) * M * N;
  const int n0 = tile_row * kTile;
#if defined(__HIP_PLATFORM_AMD__)
#if defined(__gfx1200__) || defined(__gfx1201__)
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int m = m_base + mt * kTokTile + col;
    if (m < M) {
#pragma unroll
      for (int j = 0; j < 8; ++j) out[static_cast<size_t>(m) * N + n0 + half + j] = acc[mt][j];
    }
  }
#endif
#else
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int m = m_base + mt * kTokTile + 2 * tq;
    if (m < M) {
      out[static_cast<size_t>(m) * N + n0 + g] = acc[mt][0];
      out[static_cast<size_t>(m) * N + n0 + g + 8] = acc[mt][2];
    }
    if (m + 1 < M) {
      out[static_cast<size_t>(m + 1) * N + n0 + g] = acc[mt][1];
      out[static_cast<size_t>(m + 1) * N + n0 + g + 8] = acc[mt][3];
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Finish: one CTA per (token, output chunk). chunk == rot_out when rotating.
// ---------------------------------------------------------------------------
struct RotationRepair {
  const float* xr = nullptr;
  const uint32_t* streams = nullptr;
  const uint8_t* repair_rows = nullptr;
  const uint32_t* subnormal_masks = nullptr;
  int mask_words = 0;
  int summary_words = 0;
  Code code{};
  int family = 0;
  int K = 0;
  float centre = 0.f;
};

__device__ __forceinline__ uint32_t repair_step_word(const RotationRepair& repair, const uint32_t* tile, int step) {
  if (repair.family == 0) return step_word<0>(tile, step, repair.code);
  if (repair.family == 1) return step_word<1>(tile, step, repair.code);
  return step_word<2>(tile, step, repair.code);
}

__device__ __noinline__ float recover_rotated_product(
    const RotationRepair& repair, int m, int n, double unit, float scale) {
  const int tiles_k = repair.K / kTile;
  const uint32_t* tile = repair.streams + static_cast<size_t>(n / kTile) * tiles_k * repair.code.W;
  const float* x = repair.xr + static_cast<size_t>(m) * repair.K;
  double acc = 0.0;
  for (int k_tile = 0; k_tile < tiles_k; ++k_tile, tile += repair.code.W) {
    for (int group = 0; group < 4; ++group) {
      const int step = (n % kTile) * 4 + group;
      const uint32_t word = repair_step_word(repair, tile, step);
      for (int lane = 0; lane < 4; ++lane) {
        const double weight = static_cast<double>((word >> (8 * lane)) & 255u) - repair.centre;
        acc += static_cast<double>(x[k_tile * kTile + group * 4 + lane]) * weight;
      }
    }
  }
  return static_cast<float>(acc * unit * scale);
}

__device__ __noinline__ double recover_subnormal_terms(const RotationRepair& repair, int m, int n, double centre) {
  const int tiles_k = repair.K / kTile;
  const uint32_t* tiles = repair.streams + static_cast<size_t>(n / kTile) * tiles_k * repair.code.W;
  const float* x = repair.xr + static_cast<size_t>(m) * repair.K;
  const uint32_t* masks = repair.subnormal_masks +
                          static_cast<size_t>(m) * (repair.mask_words + repair.summary_words);
  double acc = 0.0;
  for (int group = 0; group < repair.summary_words; ++group) {
    uint32_t summary = masks[repair.mask_words + group];
    while (summary != 0) {
      const int word = group * kWarp + __ffs(summary) - 1;
      uint32_t mask = masks[word];
      while (mask != 0) {
        const int k = word * kWarp + __ffs(mask) - 1;
        const uint32_t* tile = tiles + static_cast<size_t>(k / kTile) * repair.code.W;
        const int step = (n % kTile) * 4 + (k % kTile) / 4;
        const uint32_t codes = repair_step_word(repair, tile, step);
        const double weight = static_cast<double>((codes >> (8 * (k % 4))) & 255u) - centre;
        acc += static_cast<double>(x[k]) * weight;
        mask &= mask - 1;
      }
      summary &= summary - 1;
    }
  }
  return acc;
}

__device__ __forceinline__ float sum_splits(const float* partial, int splits, int M, int N, int m, int n) {
  float acc = 0.f;
  for (int s = 0; s < splits; ++s) acc += partial[(static_cast<size_t>(s) * M + m) * N + n];
  return acc;
}

__device__ __forceinline__ float finish_raw_value(
    float acc, float sumx, float centre_frac, double unit, float row_scale,
    const RotationRepair& repair, uint8_t row_repair, int m, int n) {
  double product = static_cast<double>(acc) - static_cast<double>(centre_frac) * sumx;
  if ((row_repair & kRepairSubnormal) && !(row_repair & kRepairNonfinite) && isfinite(acc)) {
    // The projection sums q - floor(c); sumx already includes the omitted activations.
    product += recover_subnormal_terms(repair, m, n, repair.centre - centre_frac);
  }
  const float value = static_cast<float>(product * (unit * row_scale));
  if (repair.xr != nullptr && ((row_repair & kRepairNonfinite) || !isfinite(value))) {
    return recover_rotated_product(repair, m, n, unit, row_scale);
  }
  return value;
}

template <typename T, bool RAW, bool RAW_ROTATED = false>
__global__ void cutlass_finish_kernel(const float* __restrict__ partial, int splits, int M, const float* __restrict__ sum_parts,
                              int n_sum_parts, const __half* __restrict__ s_row, const uint32_t* __restrict__ signs,
                              const float* __restrict__ bias, T* __restrict__ out, int N, int chunk, int rotate,
                              float centre_frac, float unit, float limit, float pre, RotationRepair repair) {
  extern __shared__ __attribute__((aligned(16))) float buf[];
  const int m = blockIdx.y;
  const int base = blockIdx.x * chunk;
  const int t = threadIdx.x;
  const bool live = 8 * t < chunk;
  const bool rotating = RAW ? RAW_ROTATED : rotate;
  const uint8_t row_repair = repair.repair_rows != nullptr ? repair.repair_rows[m] : 0;
  float sumx = 0.f;
  if (RAW) {
    for (int i = 0; i < n_sum_parts; ++i) sumx += sum_parts[static_cast<size_t>(m) * n_sum_parts + i];
  }
  float v[8];
  float local_peak = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = 0.f;
    if (live) {
      const int n = base + 8 * t + i;
      a = sum_splits(partial, splits, M, N, m, n);
      if (RAW) {
        a = finish_raw_value(a, sumx, centre_frac, unit, __half2float(s_row[n]), repair, row_repair, m, n);
      }
    }
    v[i] = a;
    if (rotating) local_peak = fmaxf(local_peak, fabsf(a));
  }
  bool wide = false;
  if (rotating) {
    const bool risk = local_peak >= limit;
    if (chunk <= 8 * kWarp) {
      wide = block_any(risk);
      if (!wide) fwht8_warp(v, chunk);
    } else {
      // Use the existing shared-memory staging barrier for the range vote.
      fwht8_warp(v, chunk);
      fwht8_stage(v, buf);
      wide = __syncthreads_or(risk) != 0;
      if (!wide) fwht8_shared(v, buf, chunk);
    }
    if (wide) {
      if (live) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int n = base + 8 * t + i;
          const float acc = sum_splits(partial, splits, M, N, m, n);
          // Apply the raw pre-scale before the epilogue rounds to FP32.
          v[i] = RAW ? finish_raw_value(acc, sumx, centre_frac, static_cast<double>(unit) * pre,
                                        __half2float(s_row[n]), repair, row_repair, m, n)
                     : acc * pre;
        }
      }
      fwht8(v, buf, chunk);
    }
  }
  if (!live) return;
  float scale = rotating ? rsqrtf(static_cast<float>(chunk)) : 1.f;
  if (wide) scale *= static_cast<float>(chunk);
  const int n0 = base + 8 * t;
  const uint32_t sbits = rotating ? (signs[n0 >> 5] >> (n0 & 31)) : 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = v[i] * scale;
    if ((sbits >> i) & 1u) a = -a;
    if (bias) a += bias[n0 + i];
    out[static_cast<size_t>(m) * N + n0 + i] = static_cast<T>(a);
  }
}

Code make_code(int64_t family, int64_t L, int64_t kS, int64_t W, int64_t Wc, int64_t f_bits, int64_t sc,
               int64_t delta) {
  TORCH_CHECK(family >= 0 && family <= 2, "FITQ: invalid code family");
  TORCH_CHECK(W > 0 && W <= kMaxWords && Wc > 0 && Wc <= W && L > 0 && L <= 32 && kS > 0,
              "FITQ: invalid code constants");
  return Code{static_cast<int>(L), static_cast<int>(kS), static_cast<int>(W), static_cast<int>(Wc),
              static_cast<int>(f_bits), static_cast<int>(sc), static_cast<int>(delta)};
}

int chunk_threads(int chunk) { return chunk / 8 < kWarp ? kWarp : chunk / 8; }

void check_cuda(const at::Tensor& t, at::ScalarType dtype, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dtype, "FITQ: ", name,
              " must be a contiguous CUDA tensor of dtype ", dtype);
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> fitq_rotate_in(const at::Tensor& x, const at::Tensor& signs, int64_t chunk,
                                                  bool rotate) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "FITQ rotate_in: x must be contiguous [M, K]");
  check_cuda(signs, at::kInt, "signs");
  const int64_t M = x.size(0), K = x.size(1);
  TORCH_CHECK(chunk >= 16 && chunk <= 4096 && (chunk & (chunk - 1)) == 0 && K % chunk == 0,
              "FITQ rotate_in: chunk must be a power of two in [16, 4096] dividing K");
  const at::cuda::CUDAGuard guard(x.device());
  auto xr = at::empty({M, K}, x.options().dtype(at::kFloat));
  auto parts = at::empty({M, K / chunk}, x.options().dtype(at::kFloat));
  if (M == 0) return {xr, parts};
  const dim3 grid(static_cast<unsigned>(K / chunk), static_cast<unsigned>(M));
  const int threads = chunk_threads(static_cast<int>(chunk));
  const float pre = 1.0f / static_cast<float>(chunk);
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "fitq_rotate_in", [&] {
    cutlass_rotate_in_kernel<scalar_t><<<grid, threads, chunk * sizeof(float), stream>>>(
        x.data_ptr<scalar_t>(), reinterpret_cast<const uint32_t*>(signs.data_ptr<int32_t>()), xr.data_ptr<float>(),
        parts.data_ptr<float>(), static_cast<int>(K), static_cast<int>(chunk), rotate ? 1 : 0, pre);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {xr, parts};
}

at::Tensor fitq_gemv(const at::Tensor& xr, const at::Tensor& streams, int64_t N, int64_t family, int64_t L, int64_t kS,
                     int64_t W, int64_t Wc, int64_t f_bits, int64_t sc, int64_t delta, double centre_int,
                     int64_t splits) {
  check_cuda(xr, at::kFloat, "xr");
  check_cuda(streams, at::kInt, "streams");
  const int64_t M = xr.size(0), K = xr.size(1);
  TORCH_CHECK(M >= 1 && M <= 8, "FITQ gemv: 1 <= M <= 8");
  TORCH_CHECK(N % kTile == 0 && K % kTile == 0, "FITQ gemv: N and K must be multiples of 16");
  TORCH_CHECK(streams.numel() == (N / kTile) * (K / kTile) * W, "FITQ gemv: stream size mismatch");
  const Code c = make_code(family, L, kS, W, Wc, f_bits, sc, delta);
  const int tiles_k = static_cast<int>(K / kTile);
  splits = std::max<int64_t>(1, std::min<int64_t>(splits, tiles_k));
  const int tiles_per_split = static_cast<int>((tiles_k + splits - 1) / splits);
  splits = (tiles_k + tiles_per_split - 1) / tiles_per_split;
  const size_t smem = static_cast<size_t>(M) * tiles_per_split * kTile * sizeof(float);
  TORCH_CHECK(smem <= 48 * 1024, "FITQ gemv: activation slice exceeds 48 KiB; raise `splits`");
  const at::cuda::CUDAGuard guard(xr.device());
  auto partial = at::empty({splits, M, N}, xr.options());
  constexpr int WARPS = 4;
  const dim3 grid(static_cast<unsigned>((N / kTile + WARPS - 1) / WARPS), static_cast<unsigned>(splits));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* s = reinterpret_cast<const uint32_t*>(streams.data_ptr<int32_t>());
  const float ci = static_cast<float>(centre_int);

#define FITQ_GEMV(MM, FF)                                                                                      \
  cutlass_gemv_kernel<MM, FF, WARPS><<<grid, WARPS * kWarp, smem, stream>>>(xr.data_ptr<float>(), s, partial.data_ptr<float>(), \
                                                                 static_cast<int>(N), static_cast<int>(K), c, ci,  \
                                                                 tiles_per_split)
#define FITQ_GEMV_M(FF)            \
  switch (M) {                     \
    case 1: FITQ_GEMV(1, FF); break; \
    case 2: FITQ_GEMV(2, FF); break; \
    case 3: FITQ_GEMV(3, FF); break; \
    case 4: FITQ_GEMV(4, FF); break; \
    case 5: FITQ_GEMV(5, FF); break; \
    case 6: FITQ_GEMV(6, FF); break; \
    case 7: FITQ_GEMV(7, FF); break; \
    default: FITQ_GEMV(8, FF); break; \
  }
  if (family == 0) {
    FITQ_GEMV_M(0)
  } else if (family == 1) {
    FITQ_GEMV_M(1)
  } else {
    FITQ_GEMV_M(2)
  }
#undef FITQ_GEMV_M
#undef FITQ_GEMV
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return partial;
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> fitq_narrow_rotated(const at::Tensor& xr, at::ScalarType dtype) {
  check_cuda(xr, at::kFloat, "xr");
  TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, "FITQ narrow: unsupported activation dtype ", dtype);
  const int64_t M = xr.size(0), K = xr.size(1);
  const at::cuda::CUDAGuard guard(xr.device());
  auto narrowed = at::empty(xr.sizes(), xr.options().dtype(dtype));
  auto repair_rows = at::empty({M}, xr.options().dtype(at::kByte));
  const int64_t mask_words = (K + kWarp - 1) / kWarp;
  const int64_t summary_words = (mask_words + kWarp - 1) / kWarp;
  auto subnormal_masks = at::empty({M, mask_words + summary_words}, xr.options().dtype(at::kInt));
  if (M == 0) return {narrowed, repair_rows, subnormal_masks};
  auto* masks = reinterpret_cast<uint32_t*>(subnormal_masks.data_ptr<int32_t>());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 256;
  if (dtype == at::kHalf) {
    cutlass_narrow_rotated_kernel<at::Half><<<static_cast<unsigned>(M), threads, 0, stream>>>(
        xr.data_ptr<float>(), narrowed.data_ptr<at::Half>(), repair_rows.data_ptr<uint8_t>(), masks,
        static_cast<int>(K), static_cast<int>(mask_words), static_cast<int>(summary_words));
  } else {
    cutlass_narrow_rotated_kernel<at::BFloat16><<<static_cast<unsigned>(M), threads, 0, stream>>>(
        xr.data_ptr<float>(), narrowed.data_ptr<at::BFloat16>(), repair_rows.data_ptr<uint8_t>(), masks,
        static_cast<int>(K), static_cast<int>(mask_words), static_cast<int>(summary_words));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {narrowed, repair_rows, subnormal_masks};
}

at::Tensor fitq_dequant_impl(const at::Tensor& streams, const at::Tensor& s_row, int64_t N, int64_t K, int64_t family,
                             int64_t L, int64_t kS, int64_t W, int64_t Wc, int64_t f_bits, int64_t sc,
                             int64_t delta, double centre, double unit, at::ScalarType out_dtype,
                             bool apply_row_scale = true) {
  check_cuda(streams, at::kInt, "streams");
  check_cuda(s_row, at::kHalf, "s_row");
  TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kHalf || out_dtype == at::kBFloat16,
              "FITQ dequant: unsupported output dtype ", out_dtype);
  TORCH_CHECK(N % kTile == 0 && K % kTile == 0 && s_row.numel() == N, "FITQ dequant: invalid shape");
  TORCH_CHECK(streams.numel() == (N / kTile) * (K / kTile) * W, "FITQ dequant: stream size mismatch");
  const Code c = make_code(family, L, kS, W, Wc, f_bits, sc, delta);
  const at::cuda::CUDAGuard guard(streams.device());
  auto out = at::empty({N, K}, streams.options().dtype(out_dtype));
  const dim3 grid(static_cast<unsigned>((K / kTile + kDequantTiles - 1) / kDequantTiles), static_cast<unsigned>(N / kTile));
  const int threads = kDequantTiles * kSteps;
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* s = reinterpret_cast<const uint32_t*>(streams.data_ptr<int32_t>());
  const auto* sr = apply_row_scale ? reinterpret_cast<const __half*>(s_row.data_ptr<at::Half>()) : nullptr;
  const float cf = static_cast<float>(centre), uf = static_cast<float>(unit);
#define FITQ_DEQUANT_LAUNCH(T)                                                                                     \
  do {                                                                                                             \
    auto* o = out.data_ptr<T>();                                                                                   \
    if (family == 0) {                                                                                             \
      cutlass_dequant_kernel<0, T><<<grid, threads, 0, stream>>>(s, sr, o, static_cast<int>(N), static_cast<int>(K), c, cf, uf); \
    } else if (family == 1) {                                                                                      \
      cutlass_dequant_kernel<1, T><<<grid, threads, 0, stream>>>(s, sr, o, static_cast<int>(N), static_cast<int>(K), c, cf, uf); \
    } else {                                                                                                       \
      cutlass_dequant_kernel<2, T><<<grid, threads, 0, stream>>>(s, sr, o, static_cast<int>(N), static_cast<int>(K), c, cf, uf); \
    }                                                                                                              \
  } while (0)
  if (out_dtype == at::kFloat) {
    FITQ_DEQUANT_LAUNCH(float);
  } else if (out_dtype == at::kHalf) {
    FITQ_DEQUANT_LAUNCH(at::Half);
  } else {
    FITQ_DEQUANT_LAUNCH(at::BFloat16);
  }
#undef FITQ_DEQUANT_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor fitq_dequant(const at::Tensor& streams, const at::Tensor& s_row, int64_t N, int64_t K, int64_t family,
                        int64_t L, int64_t kS, int64_t W, int64_t Wc, int64_t f_bits, int64_t sc, int64_t delta,
                        double centre, double unit) {
  return fitq_dequant_impl(streams, s_row, N, K, family, L, kS, W, Wc, f_bits, sc, delta, centre, unit,
                           at::kBFloat16);
}

at::Tensor fitq_mma_impl(const at::Tensor& xr, const at::Tensor& streams, int64_t N, int64_t family, int64_t L,
                         int64_t kS, int64_t W, int64_t Wc, int64_t f_bits, int64_t sc, int64_t delta,
                         double centre_int, int64_t splits, at::ScalarType ab_dtype,
                         const at::Tensor* narrowed = nullptr) {
  check_cuda(xr, at::kFloat, "xr");
  check_cuda(streams, at::kInt, "streams");
  TORCH_CHECK(ab_dtype == at::kHalf || ab_dtype == at::kBFloat16,
              "FITQ mma: activation dtype must be fp16 or bf16");
  const int64_t M = xr.size(0), K = xr.size(1);
  TORCH_CHECK(N % kTile == 0 && K % kTile == 0, "FITQ mma: N and K must be multiples of 16");
  TORCH_CHECK(streams.numel() == (N / kTile) * (K / kTile) * W, "FITQ mma: stream size mismatch");
  const Code c = make_code(family, L, kS, W, Wc, f_bits, sc, delta);
  const at::cuda::CUDAGuard guard(xr.device());
  at::Tensor xb = narrowed != nullptr ? *narrowed : xr.to(ab_dtype);
  TORCH_CHECK(xb.scalar_type() == ab_dtype && xb.is_contiguous() && xb.sizes() == xr.sizes(),
              "FITQ mma: narrowed activation mismatch");
  const int tiles_k = static_cast<int>(K / kTile);
  splits = std::max<int64_t>(1, std::min<int64_t>(splits, tiles_k));
  const int tiles_per_split = static_cast<int>((tiles_k + splits - 1) / splits);
  splits = (tiles_k + tiles_per_split - 1) / tiles_per_split;
  auto partial = at::empty({splits, M, N}, xr.options());
  if (M == 0) return partial;
  // GB10 runs one block per output-tile row for the whole token batch and
  // specializes the accumulator count to the tokens actually present, so a
  // 9-token batch issues two mma tiles instead of eight. Other CUDA/ROCm
  // targets keep the measured 64-token block.
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  const bool gb10 = prop->major == 12 && prop->minor == 1;
  const int mt = gb10 ? std::max(1, std::min<int>(kMmaTiles, (static_cast<int>(M) + kTokTile - 1) / kTokTile))
                      : kMmaTiles;
  const int64_t tok_block = static_cast<int64_t>(mt) * kTokTile;
  const dim3 grid(static_cast<unsigned>((N / kTile + kMmaWarps - 1) / kMmaWarps),
                  static_cast<unsigned>((M + tok_block - 1) / tok_block), static_cast<unsigned>(splits));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* x = reinterpret_cast<const uint16_t*>(xb.data_ptr());
  const auto* s = reinterpret_cast<const uint32_t*>(streams.data_ptr<int32_t>());
  const float ci = static_cast<float>(centre_int);
  const int n = static_cast<int>(N), k = static_cast<int>(K), m = static_cast<int>(M);
#define FITQ_MMA_MT(FF, TT, F16) \
  cutlass_mma_kernel<FF, TT, F16><<<grid, kMmaWarps * kWarp, 0, stream>>>(x, s, partial.data_ptr<float>(), n, k, m, c, ci, \
                                                                  tiles_per_split)
#define FITQ_MMA_MT_SWITCH(FF, F16)          \
  switch (mt) {                              \
    case 1: FITQ_MMA_MT(FF, 1, F16); break;  \
    case 2: FITQ_MMA_MT(FF, 2, F16); break;  \
    case 3: FITQ_MMA_MT(FF, 3, F16); break;  \
    case 4: FITQ_MMA_MT(FF, 4, F16); break;  \
    case 5: FITQ_MMA_MT(FF, 5, F16); break;  \
    case 6: FITQ_MMA_MT(FF, 6, F16); break;  \
    case 7: FITQ_MMA_MT(FF, 7, F16); break;  \
    default: FITQ_MMA_MT(FF, 8, F16); break; \
  }
#define FITQ_MMA_FAMILY(FF)          \
  do {                               \
    if (ab_dtype == at::kHalf) {     \
      FITQ_MMA_MT_SWITCH(FF, true)   \
    } else {                         \
      FITQ_MMA_MT_SWITCH(FF, false)  \
    }                                \
  } while (0)
  if (family == 0) {
    FITQ_MMA_FAMILY(0);
  } else if (family == 1) {
    FITQ_MMA_FAMILY(1);
  } else {
    FITQ_MMA_FAMILY(2);
  }
#undef FITQ_MMA_FAMILY
#undef FITQ_MMA_MT_SWITCH
#undef FITQ_MMA_MT
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return partial;
}

at::Tensor fitq_mma(const at::Tensor& xr, const at::Tensor& streams, int64_t N, int64_t family, int64_t L, int64_t kS,
                    int64_t W, int64_t Wc, int64_t f_bits, int64_t sc, int64_t delta, double centre_int,
                    int64_t splits) {
  return fitq_mma_impl(xr, streams, N, family, L, kS, W, Wc, f_bits, sc, delta, centre_int, splits, at::kBFloat16);
}

static at::Tensor fitq_finish_impl(
    const at::Tensor& partial, const at::Tensor& sum_parts, const at::Tensor& s_row,
    const at::Tensor& signs, const c10::optional<at::Tensor>& bias, int64_t chunk, bool rotate,
    bool raw, double centre_frac, double unit, at::ScalarType out_dtype, RotationRepair repair) {
  check_cuda(partial, at::kFloat, "partial");
  check_cuda(sum_parts, at::kFloat, "sum_parts");
  check_cuda(s_row, at::kHalf, "s_row");
  check_cuda(signs, at::kInt, "signs");
  TORCH_CHECK(partial.dim() == 3, "FITQ finish: partial must be [splits, M, N]");
  const int64_t splits = partial.size(0), M = partial.size(1), N = partial.size(2);
  TORCH_CHECK(chunk >= 16 && chunk <= 4096 && (chunk & (chunk - 1)) == 0 && N % chunk == 0,
              "FITQ finish: chunk must be a power of two in [16, 4096] dividing N");
  const float* b = nullptr;
  if (bias.has_value() && bias->defined()) {
    check_cuda(*bias, at::kFloat, "bias");
    TORCH_CHECK(bias->numel() == N, "FITQ finish: bias size mismatch");
    b = bias->data_ptr<float>();
  }
  const at::cuda::CUDAGuard guard(partial.device());
  auto out = at::empty({M, N}, partial.options().dtype(out_dtype));
  if (M == 0) return out;
  const dim3 grid(static_cast<unsigned>(N / chunk), static_cast<unsigned>(M));
  const int threads = chunk_threads(static_cast<int>(chunk));
  const float limit = FLT_MAX / static_cast<float>(chunk);
  const float pre = 1.0f / static_cast<float>(chunk);
  const float unit_arg = static_cast<float>(unit);
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "fitq_finish", [&] {
    auto launch = [&](auto raw_tag, auto rotated_tag) {
      cutlass_finish_kernel<scalar_t, decltype(raw_tag)::value, decltype(rotated_tag)::value>
          <<<grid, threads, chunk * sizeof(float), stream>>>(
          partial.data_ptr<float>(), static_cast<int>(splits), static_cast<int>(M), sum_parts.data_ptr<float>(),
          static_cast<int>(sum_parts.size(1)), reinterpret_cast<const __half*>(s_row.data_ptr<at::Half>()),
          reinterpret_cast<const uint32_t*>(signs.data_ptr<int32_t>()), b, out.data_ptr<scalar_t>(),
          static_cast<int>(N), static_cast<int>(chunk), rotate ? 1 : 0, static_cast<float>(centre_frac),
          unit_arg, limit, pre, repair);
    };
    if (raw && rotate) {
      launch(std::true_type{}, std::true_type{});
    } else if (raw) {
      launch(std::true_type{}, std::false_type{});
    } else {
      launch(std::false_type{}, std::false_type{});
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor fitq_finish(const at::Tensor& partial, const at::Tensor& sum_parts, const at::Tensor& s_row,
                       const at::Tensor& signs, const c10::optional<at::Tensor>& bias, int64_t chunk, bool rotate,
                       bool raw, double centre_frac, double unit, at::ScalarType out_dtype) {
  return fitq_finish_impl(partial, sum_parts, s_row, signs, bias, chunk, rotate,
                          raw, centre_frac, unit, out_dtype, {});
}

// One dispatcher call per linear: input rotation, GEMV (<= gemv_max tokens) or
// tile dequant + GEMM, and the fused epilogue. Python overhead per MoE expert
// call dominated decode when these were three separate torch.ops calls.
at::Tensor fitq_forward(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                        const at::Tensor& sign_in, const at::Tensor& sign_out, const c10::optional<at::Tensor>& bias,
                        int64_t N, int64_t family, int64_t L, int64_t kS, int64_t W, int64_t Wc, int64_t f_bits,
                        int64_t sc, int64_t delta, double centre, double centre_int, double unit, int64_t chunk_in,
                        int64_t chunk_out, bool rot_in, bool rot_out, int64_t splits, int64_t gemv_max,
                        int64_t mma_max) {
  TORCH_CHECK(x.dim() >= 1, "FITQ forward: x must have a feature dimension");
  const int64_t K = x.size(-1);
  auto x2 = x.reshape({-1, K});
  if (!x2.is_contiguous()) x2 = x2.contiguous();
  const int64_t M = x2.size(0);
  std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end());
  out_shape.back() = N;
  const auto x_dtype = x.scalar_type();
  TORCH_CHECK(x_dtype == at::kFloat || x_dtype == at::kHalf || x_dtype == at::kBFloat16,
              "FITQ forward: unsupported activation dtype ", x_dtype);
  const auto out_dtype = x_dtype;
  if (M == 0) return at::empty(out_shape, x.options().dtype(out_dtype));
  auto rotated = fitq_rotate_in(x2, sign_in, chunk_in, rot_in);
  const at::Tensor& xr = std::get<0>(rotated);
  const at::Tensor& parts = std::get<1>(rotated);
  const bool narrow_projection = x_dtype != at::kFloat && M > gemv_max;
  at::Tensor xr_narrow;
  at::Tensor repair_rows;
  at::Tensor subnormal_masks;
  if (narrow_projection) {
    std::tie(xr_narrow, repair_rows, subnormal_masks) = fitq_narrow_rotated(xr, x_dtype);
  }
  at::Tensor partial;
  bool raw;
  if (M <= gemv_max) {
    partial = fitq_gemv(xr, streams, N, family, L, kS, W, Wc, f_bits, sc, delta, centre_int, splits);
    raw = true;
  } else if (x_dtype != at::kFloat && M <= mma_max) {
    // Enough K splits to keep the decode's stream loads in flight; each split
    // keeps >= 4 tiles. GB10's 48 SMs and ~600 ns DRAM latency need far more
    // independent blocks than the SM80-era two-per-SM default. Small token
    // batches target ~48 tiles per split; a full 64-token block targets ~128
    // because the finish reduction also grows with M.
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    const bool gb10 = prop->major == 12 && prop->minor == 1;
    const int sms = prop->multiProcessorCount;
    const int64_t row_blocks = (N / kTile + kMmaWarps - 1) / kMmaWarps;
    const int64_t tiles_k = K / kTile;
    int64_t mma_splits;
    if (gb10) {
      // The 64-token accumulator block is replaced by MT=ceil(M/8) tiles, so
      // the per-block work grows with M. Keep ~48 K tiles per warp for small
      // batches, ~128 for a full 64-token block; the finish kernel's partial
      // reduction is also M-proportional, so over-splitting a wide batch costs
      // more than the extra decode parallelism buys.
      const int mt = std::max(1, std::min<int>(kMmaTiles, (static_cast<int>(M) + kTokTile - 1) / kTokTile));
      const int target_tiles = mt <= 2 ? 48 : (mt <= 4 ? 64 : 128);
      mma_splits = (tiles_k + target_tiles - 1) / target_tiles;
      mma_splits = std::max<int64_t>(mma_splits, (4 * sms + row_blocks - 1) / row_blocks);
      mma_splits = std::min<int64_t>(mma_splits, 16);
    } else {
      const int64_t tok_blocks = (M + kMmaTokens - 1) / kMmaTokens;
      mma_splits = (2 * sms + row_blocks * tok_blocks - 1) / (row_blocks * tok_blocks);
    }
    mma_splits = std::max<int64_t>(1, std::min<int64_t>(mma_splits, std::max<int64_t>(1, tiles_k / 4)));
    partial = fitq_mma_impl(xr, streams, N, family, L, kS, W, Wc, f_bits, sc, delta, centre_int, mma_splits,
                            x_dtype, &xr_narrow);
    raw = true;
  } else {
    // Keep 16-bit GEMM weights exact by decoding q - floor(c) into the
    // workspace. The shared epilogue applies the checkpoint scales in wide
    // arithmetic, as it does for fused MMA and GEMV.
    raw = narrow_projection;
    auto w = fitq_dequant_impl(streams, s_row, N, K, family, L, kS, W, Wc, f_bits, sc, delta,
                               raw ? centre_int : centre, raw ? 1.0 : unit, x_dtype, !raw);
    partial = (raw ? at::mm(xr_narrow, w.t(), at::kFloat) : at::mm(xr, w.t())).unsqueeze(0);
  }
  RotationRepair repair;
  if (raw) {
    repair.xr = xr.data_ptr<float>();
    repair.streams = reinterpret_cast<const uint32_t*>(streams.data_ptr<int32_t>());
    repair.code = make_code(family, L, kS, W, Wc, f_bits, sc, delta);
    repair.family = static_cast<int>(family);
    repair.K = static_cast<int>(K);
    repair.centre = static_cast<float>(centre);
    if (repair_rows.defined()) {
      repair.repair_rows = repair_rows.data_ptr<uint8_t>();
      repair.subnormal_masks = reinterpret_cast<const uint32_t*>(subnormal_masks.data_ptr<int32_t>());
      repair.mask_words = static_cast<int>((K + kWarp - 1) / kWarp);
      repair.summary_words = static_cast<int>(subnormal_masks.size(1)) - repair.mask_words;
    }
  }
  auto y = fitq_finish_impl(partial, parts, s_row, sign_out, bias, chunk_out, rot_out, raw, centre - centre_int,
                            unit, out_dtype, repair);
  return y.view(out_shape);
}
