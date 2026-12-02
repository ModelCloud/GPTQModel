// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// FITQ inference kernels (CUDA SM80+ and ROCm RDNA4 gfx1200/gfx1201, wave32).
//
// Decoding follows FITQ FORMAT.md v1.0 §6 (https://github.com/Morrowmake/fitq,
// Copyright 2026 Morrowmake, CC BY 4.0). y = R_out^-1(W~ R_in(x)) + b, §7.2.
//
//   rotate_in : x -> x~ = had_b(sigma_in * x) (fp32) and per-block sums of x~
//   gemv      : M <= 8 tokens. Tiles are decoded in registers; partial sums of
//               (q - floor(c)) * x~ per K-split.
//   dequant   : tiles -> bf16 W~ (rotated basis) for the large-M GEMM path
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
#include <cstdint>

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


// In-place orthonormal-free Walsh-Hadamard over `chunk` values (power of two, 16..4096)
// held 8-per-thread in `v` (thread i owns elements 8i .. 8i+7 of the chunk).
// Strides 1..4 run in registers, 8..128 through warp shuffles, >= 256 through smem.
// blockDim.x == max(32, chunk / 8); threads past chunk / 8 carry zeros.
__device__ __forceinline__ void fwht8(float* v, float* smem, int chunk) {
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
  if (chunk <= 8 * kWarp) return;
  const int t = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 8; ++i) smem[8 * t + i] = v[i];
  __syncthreads();
  for (int h = 8 * kWarp; h < chunk; h <<= 1) {
    for (int p = t; p < chunk / 2; p += blockDim.x) {
      const int lo = (p / h) * 2 * h + (p % h);
      const float a = smem[lo], b = smem[lo + h];
      smem[lo] = a + b;
      smem[lo + h] = a - b;
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = smem[8 * t + i];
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
__global__ void rotate_in_kernel(const T* __restrict__ x, const uint32_t* __restrict__ signs, float* __restrict__ xr,
                                 float* __restrict__ sum_parts, int K, int chunk, int rotate) {
  extern __shared__ float buf[];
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
  const float scale = rotate ? rsqrtf(static_cast<float>(chunk)) : 1.f;
  float local = 0.f;
  if (live) {
    float4* out = reinterpret_cast<float4*>(xr + static_cast<size_t>(m) * K + base + 8 * t);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] *= scale;
      local += v[i];
    }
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
__global__ __launch_bounds__(WARPS* kWarp) void gemv_kernel(const float* __restrict__ xr,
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
// Dequant: one thread per step; writes bf16 W~ = (q - c) * unit * s_row.
// ---------------------------------------------------------------------------
template <int FAMILY>
__global__ void dequant_kernel(const uint32_t* __restrict__ streams, const __half* __restrict__ s_row,
                               at::BFloat16* __restrict__ out, int N, int K, Code c, float centre, float unit) {
  __shared__ uint32_t sw[4][kMaxWords];
  const int local_tile = threadIdx.x / kSteps;
  const int t = threadIdx.x % kSteps;
  const int tiles_k = K / kTile;
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * 4 + local_tile;
  const int64_t total = static_cast<int64_t>(N / kTile) * tiles_k;
  const bool live = tile < total;
  if (live) {
    for (int i = t; i < c.W; i += kSteps) sw[local_tile][i] = streams[tile * c.W + i];
  }
  __syncthreads();
  if (!live) return;
  const uint32_t r = step_word<FAMILY>(sw[local_tile], t, c);
  const int tile_row = static_cast<int>(tile / tiles_k);
  const int tile_col = static_cast<int>(tile % tiles_k);
  const int row = tile_row * kTile + (t >> 2);
  const int col = tile_col * kTile + 4 * (t & 3);
  const float s = __half2float(s_row[row]);
  at::BFloat16* dst = out + static_cast<size_t>(row) * K + col;
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const float q = static_cast<float>((r >> (8 * v)) & 255u);
    dst[v] = static_cast<at::BFloat16>(((q - centre) * unit) * s);
  }
}

// ---------------------------------------------------------------------------
// Finish: one CTA per (token, output chunk). chunk == rot_out when rotating.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void finish_kernel(const float* __restrict__ partial, int splits, int M, const float* __restrict__ sum_parts,
                              int n_sum_parts, const __half* __restrict__ s_row, const uint32_t* __restrict__ signs,
                              const float* __restrict__ bias, T* __restrict__ out, int N, int chunk, int rotate,
                              int raw, float centre_frac, float unit) {
  extern __shared__ float buf[];
  const int m = blockIdx.y;
  const int base = blockIdx.x * chunk;
  const int t = threadIdx.x;
  const bool live = 8 * t < chunk;
  float sumx = 0.f;
  if (raw) {
    for (int i = 0; i < n_sum_parts; ++i) sumx += sum_parts[static_cast<size_t>(m) * n_sum_parts + i];
  }
  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = 0.f;
    if (live) {
      const int n = base + 8 * t + i;
      for (int s = 0; s < splits; ++s) a += partial[(static_cast<size_t>(s) * M + m) * N + n];
      if (raw) a = (a - centre_frac * sumx) * unit * __half2float(s_row[n]);
    }
    v[i] = a;
  }
  if (rotate) fwht8(v, buf, chunk);
  if (!live) return;
  const float scale = rotate ? rsqrtf(static_cast<float>(chunk)) : 1.f;
  const int n0 = base + 8 * t;
  const uint32_t sbits = rotate ? (signs[n0 >> 5] >> (n0 & 31)) : 0u;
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
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "fitq_rotate_in", [&] {
    rotate_in_kernel<scalar_t><<<grid, threads, chunk * sizeof(float), stream>>>(
        x.data_ptr<scalar_t>(), reinterpret_cast<const uint32_t*>(signs.data_ptr<int32_t>()), xr.data_ptr<float>(),
        parts.data_ptr<float>(), static_cast<int>(K), static_cast<int>(chunk), rotate ? 1 : 0);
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
  gemv_kernel<MM, FF, WARPS><<<grid, WARPS * kWarp, smem, stream>>>(xr.data_ptr<float>(), s, partial.data_ptr<float>(), \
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

at::Tensor fitq_dequant(const at::Tensor& streams, const at::Tensor& s_row, int64_t N, int64_t K, int64_t family,
                        int64_t L, int64_t kS, int64_t W, int64_t Wc, int64_t f_bits, int64_t sc, int64_t delta,
                        double centre, double unit) {
  check_cuda(streams, at::kInt, "streams");
  check_cuda(s_row, at::kHalf, "s_row");
  TORCH_CHECK(N % kTile == 0 && K % kTile == 0 && s_row.numel() == N, "FITQ dequant: invalid shape");
  TORCH_CHECK(streams.numel() == (N / kTile) * (K / kTile) * W, "FITQ dequant: stream size mismatch");
  const Code c = make_code(family, L, kS, W, Wc, f_bits, sc, delta);
  const at::cuda::CUDAGuard guard(streams.device());
  auto out = at::empty({N, K}, streams.options().dtype(at::kBFloat16));
  const int64_t tiles = (N / kTile) * (K / kTile);
  const unsigned blocks = static_cast<unsigned>((tiles + 3) / 4);
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* s = reinterpret_cast<const uint32_t*>(streams.data_ptr<int32_t>());
  const auto* sr = reinterpret_cast<const __half*>(s_row.data_ptr<at::Half>());
  auto* o = out.data_ptr<at::BFloat16>();
  const float cf = static_cast<float>(centre), uf = static_cast<float>(unit);
  if (family == 0) {
    dequant_kernel<0><<<blocks, 4 * kSteps, 0, stream>>>(s, sr, o, static_cast<int>(N), static_cast<int>(K), c, cf, uf);
  } else if (family == 1) {
    dequant_kernel<1><<<blocks, 4 * kSteps, 0, stream>>>(s, sr, o, static_cast<int>(N), static_cast<int>(K), c, cf, uf);
  } else {
    dequant_kernel<2><<<blocks, 4 * kSteps, 0, stream>>>(s, sr, o, static_cast<int>(N), static_cast<int>(K), c, cf, uf);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor fitq_finish(const at::Tensor& partial, const at::Tensor& sum_parts, const at::Tensor& s_row,
                       const at::Tensor& signs, const c10::optional<at::Tensor>& bias, int64_t chunk, bool rotate,
                       bool raw, double centre_frac, double unit, at::ScalarType out_dtype) {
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
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, out_dtype, "fitq_finish", [&] {
    finish_kernel<scalar_t><<<grid, threads, chunk * sizeof(float), stream>>>(
        partial.data_ptr<float>(), static_cast<int>(splits), static_cast<int>(M), sum_parts.data_ptr<float>(),
        static_cast<int>(sum_parts.size(1)), reinterpret_cast<const __half*>(s_row.data_ptr<at::Half>()),
        reinterpret_cast<const uint32_t*>(signs.data_ptr<int32_t>()), b, out.data_ptr<scalar_t>(),
        static_cast<int>(N), static_cast<int>(chunk), rotate ? 1 : 0, raw ? 1 : 0, static_cast<float>(centre_frac),
        static_cast<float>(unit));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
