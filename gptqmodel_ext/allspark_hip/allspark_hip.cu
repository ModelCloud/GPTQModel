// SPDX-FileCopyrightText: 2025 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// AllSpark W8A16 fused GEMM for AMD RDNA4 (gfx1200 / gfx1201).
//
// Structure follows the CUDA kernel in gptqmodel_ext/allspark:
//   * split-K over the K dimension, non-fused fp32 partials + reduce kernel
//   * a tile parameter struct (BlockTileSplitkParams)
//   * group-major scale / zero-point applied to the dequantised weight fragment
//   * identical torch op signatures (see allspark_torch_hip.cpp)
//
// What had to be rewritten (see allspark_utils_hip.cuh for the full table):
//   * cp.async  -> register-resident prefetch; no shared-memory staging
//   * ldmatrix  -> direct 16B global loads (the repack already emits fragment
//                  order, so no lane permutation is needed)
//   * mma.sync  -> v_wmma_f32_16x16x16_{f16,bf16}_w32_gfx12
//   * prmt      -> v_perm_b32
//   * cuBLAS    -> not used; large-M wide-N prefill falls back to an explicit
//                  dequant + matmul in Python (temporary, never cached)
//
// gfx1250 note: gfx1250 exposes `global_load_async_to_lds_b128`; a future
// staging path can replace the register prefetch there, but only the gfx12
// register-resident path is implemented today.

#include "allspark_utils_hip.cuh"

#include <cstddef>
#include <cstdint>

namespace allspark_hip {

// ---------------------------------------------------------------------------
// Tile configuration
// ---------------------------------------------------------------------------
constexpr int kBlock = 128;          // 4 wave32 warps
constexpr int kWarps = kBlock / 32;
constexpr int kNPerWarp = 32;        // one (n-tile pair) = 2 x 16 columns
constexpr int kNtile = kWarps * kNPerWarp;  // 128 columns per block
constexpr int kKTile = 16;           // k per WMMA step

constexpr int kBytesPerPairTile = 512;  // 32 n x 16 k uint8, fragment ordered

// Pick the M tile for a launch: small batches stay on one 16-row tile while
// larger batches reuse each dequantised weight tile across up to four tiles.
inline int pick_mtile(int M) {
  if (M <= 16) return 16;
  if (M <= 32) return 32;
  if (M <= 64) return 64;
  return 32;
}

// Sentinel written by the kernel; the host verifies it once at load time so a
// silently-empty kernel body (the `#if __CUDA_ARCH__` failure mode) is caught.
constexpr uint32_t kRanMagic = 0x41535350u;  // "ASSP"

// ---------------------------------------------------------------------------
// Fragment helpers
// ---------------------------------------------------------------------------
template <typename FType>
struct WmmaTraits;

template <>
struct WmmaTraits<f16_t> {
  using vec_t = v8f16;
  static __device__ __forceinline__ v8f32 mm(vec_t a, vec_t b, v8f32 c) {
    return wmma_f16(a, b, c);
  }
};

template <>
struct WmmaTraits<bf16_t> {
  using vec_t = v8bf16;
  static __device__ __forceinline__ v8f32 mm(vec_t a, vec_t b, v8f32 c) {
    return wmma_bf16(a, b, c);
  }
};

union U4Frag16 {
  uint4 u;
  v8f16 v;
};

union U4FragBF {
  uint4 u;
  v8bf16 v;
};

// Dequantise 8 uint8 codes (two packed 4-byte words) into one 16x16x16 B
// fragment, applying the per-N zero point and scale.
//
// `zero` is the zero point **code** in the quantised domain (AWQ qzeros),
// so the weight is exactly (code - zero) * scale. GPTQ 8-bit is the neutral
// case zero = 128, which is also the value the kernel uses when HAS_ZP is
// false. Note this differs from the CUDA AllSpark kernel, which subtracts the
// zero point after the bias-128 conversion and therefore needs a
// pre-adjusted (zero - 128) input; the HIP entry point takes the code as-is.
// Group-constant dequantisation parameters, prepared once when the k-loop
// enters a new scale/zero group so no conversion happens inside the loop.
struct DequantParams {
  __half2 scale_h2;
  __half2 zero_h2;
  float scale;
  float bias;  // 2^23 + zero code (bf16 path)
};

template <typename FType, bool HAS_ZP>
__device__ __forceinline__ void dequant_pair(uint32_t w0, uint32_t w1,
                                             const DequantParams& q,
                                             typename WmmaTraits<FType>::vec_t& out) {
  uint32_t o[4];
  if constexpr (__is_same(FType, f16_t)) {
    cvt_8bx4_to_16bx4_bias128(w0, o[0], o[1]);
    cvt_8bx4_to_16bx4_bias128(w1, o[2], o[3]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      U32Half2 t;
      t.u = o[i];
      // cvt() already removed 128, so fold the remaining offset in here:
      //   (code - 128) - (zero - 128) == code - zero.
      if constexpr (HAS_ZP) t.h2 = __hsub2(t.h2, q.zero_h2);
      t.h2 = __hmul2(t.h2, q.scale_h2);
      o[i] = t.u;
    }
    U4Frag16 f;
    f.u = make_uint4(o[0], o[1], o[2], o[3]);
    out = f.v;
  } else {
    // The zero point is applied before the scale inside the fp32 conversion,
    // so bf16 sees (code - zero) * scale with no double rounding.
    const float bias = HAS_ZP ? q.bias : (kTwoPow23 + 128.0f);
    cvt_8bx4_to_16bx4_bf16_scaled_bias(w0, q.scale, bias, o[0], o[1]);
    cvt_8bx4_to_16bx4_bf16_scaled_bias(w1, q.scale, bias, o[2], o[3]);
    U4FragBF f;
    f.u = make_uint4(o[0], o[1], o[2], o[3]);
    out = f.v;
  }
}

// ---------------------------------------------------------------------------
// GEMM kernel
// ---------------------------------------------------------------------------
// Register-resident W8A16 GEMM.  The repack already emits WMMA fragment order,
// so each lane loads its 16-byte A and B fragments directly from global memory
// (one coalesced 512-byte transaction per warp and k-tile for B) and pipelines
// the next k-tile in registers while the tensor cores consume the current one.
// No shared memory and no block-wide barriers are needed.
//
// MTILE is the number of 16-row output tiles computed by one block.  Every
// warp owns a 32-column pair and all MTILE row tiles, so the dequantised B
// fragment is reused across the row tiles (larger M amortises the weight read
// and the dequantisation work).
template <typename FType, bool HAS_ZP, int MTILE>
__global__ __launch_bounds__(kBlock) void cutlass_allspark_w8a16_kernel(
    SM8x_GEMM_W8A16_Splitk_Params<FType, uint8_t> p, uint32_t* ran) {
  static_assert(MTILE == 16 || MTILE == 32 || MTILE == 64,
                "MTILE must be 16, 32 or 64");
  constexpr int kMTiles = MTILE / 16;

  const int tid = threadIdx.x;
  const int lane = tid % kWarpSize;
  const int warp = tid / kWarpSize;

  const int m0 = blockIdx.x * MTILE;
  const int n0 = blockIdx.y * kNtile;
  const int split = blockIdx.z;

  const int kt_total = p.K / kKTile;
  const int kt_per_split = (kt_total + p.SplitK - 1) / p.SplitK;
  const int kt_begin = split * kt_per_split;
  const int kt_end = min(kt_total, kt_begin + kt_per_split);
  const int nkt = kt_end - kt_begin;
  if (nkt <= 0) return;

  if (ran != nullptr && tid == 0 && blockIdx.x == 0 && blockIdx.y == 0 &&
      blockIdx.z == 0) {
    *ran = kRanMagic;
  }

  // This block owns n in [n0, n0 + kNtile). Warp w owns the 32-column pair
  // (n0 + 32*w). The repack stores each (pair, kt) tile as 512 contiguous
  // bytes in WMMA fragment order, so lane l reads bytes [l*16, l*16+16).
  const int pair = n0 / kNPerWarp + warp;
  const int npairs = p.N32 / kNPerWarp;
  const bool pair_ok = pair < npairs;
  const uint8_t* bptr =
      p.B_ptr + static_cast<size_t>(pair) * kt_total * kBytesPerPairTile +
      lane * 16;

  // Per-lane output columns: the pair's first 16-column tile is lane%16, the
  // second is 16 columns further.
  const int n_a = n0 + warp * kNPerWarp + (lane % 16);
  const int n_b = n_a + 16;

  const int a_row_lane = lane % 16;
  const int a_koff = (lane / 16) * 8;

  auto load_b = [&](int kt) -> uint4 {
    if (!pair_ok) return make_uint4(0, 0, 0, 0);
    return *reinterpret_cast<const uint4*>(
        bptr + static_cast<size_t>(kt) * kBytesPerPairTile);
  };
  auto load_a = [&](int kt, int mt) -> uint4 {
    const int row = m0 + mt * 16 + a_row_lane;
    if (row >= p.M) return make_uint4(0, 0, 0, 0);
    const FType* src = p.A_ptr + static_cast<size_t>(row) * p.K +
                       kt * kKTile + a_koff;
    return *reinterpret_cast<const uint4*>(src);
  };

  // Grouped scale/zero live group-major at [group * N32 + n]. One group spans
  // group_tiles k-tiles; reload only when the pipeline crosses a boundary.
  const int group_tiles = p.GroupSize / kKTile;
  int loaded_group = -1;
  DequantParams qa{}, qb{};
  auto load_group = [&](int group) {
    const size_t base = static_cast<size_t>(group) * p.N32;
    const float scale_a = static_cast<float>(p.B_scale_ptr[base + n_a]);
    const float scale_b = static_cast<float>(p.B_scale_ptr[base + n_b]);
    float zero_a = 128.0f, zero_b = 128.0f;
    if constexpr (HAS_ZP) {
      zero_a = static_cast<float>(p.B_zero_ptr[base + n_a]);
      zero_b = static_cast<float>(p.B_zero_ptr[base + n_b]);
    }
    if constexpr (__is_same(FType, f16_t)) {
      qa.scale_h2 = __half2half2(__float2half_rn(scale_a));
      qb.scale_h2 = __half2half2(__float2half_rn(scale_b));
      if constexpr (HAS_ZP) {
        qa.zero_h2 = __half2half2(static_cast<__half>(zero_a - 128.0f));
        qb.zero_h2 = __half2half2(static_cast<__half>(zero_b - 128.0f));
      }
    } else {
      qa.scale = scale_a;
      qb.scale = scale_b;
      qa.bias = kTwoPow23 + zero_a;
      qb.bias = kTwoPow23 + zero_b;
    }
  };

  v8f32 c0[kMTiles], c1[kMTiles];
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
    for (int j = 0; j < kFragElems; ++j) {
      c0[mt][j] = 0.0f;
      c1[mt][j] = 0.0f;
    }
  }

  using VecT = typename WmmaTraits<FType>::vec_t;
  uint4 b_cur = load_b(kt_begin);
  uint4 a_cur[kMTiles];
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) a_cur[mt] = load_a(kt_begin, mt);

#pragma unroll 4
  for (int i = 0; i < nkt; ++i) {
    const int kt = kt_begin + i;
    const int g = kt / group_tiles;
    if (g != loaded_group) {
      load_group(g);
      loaded_group = g;
    }

    // Dequantise B once and reuse it for every row tile.
    VecT bv0, bv1;
    dequant_pair<FType, HAS_ZP>(b_cur.x, b_cur.y, qa, bv0);
    dequant_pair<FType, HAS_ZP>(b_cur.z, b_cur.w, qb, bv1);

    uint4 b_next = make_uint4(0, 0, 0, 0);
    uint4 a_next[kMTiles];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) a_next[mt] = make_uint4(0, 0, 0, 0);
    if (i + 1 < nkt) {
      b_next = load_b(kt + 1);
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) a_next[mt] = load_a(kt + 1, mt);
    }

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      VecT av;
      if constexpr (__is_same(FType, f16_t)) {
        U4Frag16 au;
        au.u = a_cur[mt];
        av = au.v;
      } else {
        U4FragBF au;
        au.u = a_cur[mt];
        av = au.v;
      }
      c0[mt] = WmmaTraits<FType>::mm(av, bv0, c0[mt]);
      c1[mt] = WmmaTraits<FType>::mm(av, bv1, c1[mt]);
    }

    b_cur = b_next;
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) a_cur[mt] = a_next[mt];
  }

  // ---- epilogue ---------------------------------------------------------
  // C is column-distributed: lane l owns rows (l/16)*8 + j for column l%16.
  const int c_col_a = n_a;
  const int c_col_b = n_b;
  const bool store_split = p.SplitK > 1;
  const bool out32 = (p.C32_ptr != nullptr) && !store_split;
  const size_t split_stride = static_cast<size_t>(p.M) * p.N;

  // Bias is added to the FP32 accumulator, never to an already rounded output:
  // an FP16 partial sum of 65536 plus a -32768 bias is finite (32768), but
  // rounding 65536 to FP16 first yields inf. Split-K partials stay unbiased
  // (the reduce kernel applies it once), and C32 (test/diagnostic) keeps the
  // plain accumulators so the oracle stays comparable.
  const bool apply_bias = !store_split && !out32 && p.C_bias_ptr != nullptr;
  const bool bias32 = p.C_bias_f32 != 0;
  float bias_a = 0.0f, bias_b = 0.0f;
  if (apply_bias) {
    if (bias32) {
      const float* bp = reinterpret_cast<const float*>(p.C_bias_ptr);
      bias_a = c_col_a < p.N ? bp[c_col_a] : 0.0f;
      bias_b = c_col_b < p.N ? bp[c_col_b] : 0.0f;
    } else {
      const FType* bp = reinterpret_cast<const FType*>(p.C_bias_ptr);
      bias_a = c_col_a < p.N ? static_cast<float>(bp[c_col_a]) : 0.0f;
      bias_b = c_col_b < p.N ? static_cast<float>(bp[c_col_b]) : 0.0f;
    }
  }

#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    const int c_row0 = m0 + mt * 16 + (lane / 16) * 8;
    if (store_split) {
      float* base = p.C_tmp_ptr + static_cast<size_t>(split) * split_stride;
#pragma unroll
      for (int j = 0; j < kFragElems; ++j) {
        const int row = c_row0 + j;
        if (row < p.M) {
          if (c_col_a < p.N) base[static_cast<size_t>(row) * p.N + c_col_a] = c0[mt][j];
          if (c_col_b < p.N) base[static_cast<size_t>(row) * p.N + c_col_b] = c1[mt][j];
        }
      }
    } else if (out32) {
#pragma unroll
      for (int j = 0; j < kFragElems; ++j) {
        const int row = c_row0 + j;
        if (row < p.M) {
          if (c_col_a < p.N) p.C32_ptr[static_cast<size_t>(row) * p.N + c_col_a] = c0[mt][j];
          if (c_col_b < p.N) p.C32_ptr[static_cast<size_t>(row) * p.N + c_col_b] = c1[mt][j];
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < kFragElems; ++j) {
        const int row = c_row0 + j;
        if (row < p.M) {
          if (c_col_a < p.N) {
            const float v = apply_bias ? c0[mt][j] + bias_a : c0[mt][j];
            p.C_ptr[static_cast<size_t>(row) * p.N + c_col_a] =
                static_cast<FType>(v);
          }
          if (c_col_b < p.N) {
            const float v = apply_bias ? c1[mt][j] + bias_b : c1[mt][j];
            p.C_ptr[static_cast<size_t>(row) * p.N + c_col_b] =
                static_cast<FType>(v);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Split-K reduce (fp32 partials -> FType)
// ---------------------------------------------------------------------------
template <typename OType>
__global__ void cutlass_splitk_reduce_kernel(const float* __restrict__ csplit,
                                     OType* __restrict__ c, int total,
                                     int splitk, int plane, int n,
                                     const void* bias, int bias32) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float sum = 0.0f;
  for (int z = 0; z < splitk; ++z) {
    sum += csplit[static_cast<size_t>(z) * plane + idx];
  }
  // The bias joins the FP32 reduction here, before the only narrowing cast.
  if (bias != nullptr) {
    const int col = idx % n;
    sum += bias32 ? reinterpret_cast<const float*>(bias)[col]
                  : static_cast<float>(reinterpret_cast<const OType*>(bias)[col]);
  }
  c[idx] = static_cast<OType>(sum);
}

// ---------------------------------------------------------------------------
// Repack: (K, N) uint8 + per-N scale/zero -> WMMA fragment order
// ---------------------------------------------------------------------------
// Output byte layout (identical total size to the CUDA N32K16 buffer):
//   for pair p (32 columns), k-tile kt (16 rows):
//     base = (p * (K/16) + kt) * 512
//     base + lane*16 + q*8 + j  =  B[(kt*16 + (lane/16)*8 + j) * N
//                                    + (p*32 + q*16 + lane%16)]
// i.e. lane l reads 16 contiguous bytes: 8 for column tile 2p, 8 for 2p+1.
__global__ void cutlass_repack_kernel(const uint8_t* __restrict__ B,
                              uint8_t* __restrict__ Bout, int K, int N, int N32,
                              int kt_total) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t per_pair = static_cast<int64_t>(kt_total) * 64;
  const int64_t total = static_cast<int64_t>(N32 / 32) * per_pair;
  if (idx >= total) return;

  const int p = static_cast<int>(idx / per_pair);
  const int rem = static_cast<int>(idx % per_pair);
  const int kt = rem / 64;
  const int c = rem % 64;
  const int lane = c / 2;
  const int q = c % 2;

  const int n = p * 32 + q * 16 + (lane % 16);
  const int kbase = kt * 16 + (lane / 16) * 8;
  uint8_t* dst = Bout + (static_cast<int64_t>(p) * kt_total + kt) * 512 +
                 lane * 16 + q * 8;
  if (n < N) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int k = kbase + j;
      dst[j] = (k < K) ? B[static_cast<int64_t>(k) * N + n] : uint8_t(0);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = uint8_t(0);
  }
}

template <typename FType>
__global__ void cutlass_pad_scale_kernel(const FType* __restrict__ src,
                                 FType* __restrict__ dst, int N, int N32,
                                 int groups, FType pad) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = groups * N32;
  if (idx >= total) return;
  const int g = idx / N32;
  const int n = idx % N32;
  dst[idx] = (n < N) ? src[g * N + n] : pad;
}

// ---------------------------------------------------------------------------
// Unpack: fragment order -> (K, N) dense, used only for the M > 16 fallback.
// The result is a per-call temporary in Python; it is never cached.
// ---------------------------------------------------------------------------
template <typename FType>
__global__ void cutlass_unpack_kernel(const uint8_t* __restrict__ Bq,
                              const FType* __restrict__ Bs,
                              const FType* __restrict__ Bz, FType* __restrict__ B,
                              int K, int N32, int kt_total,
                              int group_size, int pair_begin,
                              int pair_count, int n_start, int n_cols) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t per_pair = static_cast<int64_t>(kt_total) * 64;
  const int64_t total = static_cast<int64_t>(pair_count) * per_pair;
  if (idx >= total) return;

  const int p = pair_begin + static_cast<int>(idx / per_pair);
  const int rem = static_cast<int>(idx % per_pair);
  const int kt = rem / 64;
  const int c = rem % 64;
  const int lane = c / 2;
  const int q = c % 2;

  const int n = p * 32 + q * 16 + (lane % 16);
  if (n < n_start || n >= n_start + n_cols) return;
  const int kbase = kt * 16 + (lane / 16) * 8;
  const uint8_t* src = Bq + (static_cast<int64_t>(p) * kt_total + kt) * 512 +
                       lane * 16 + q * 8;
  const int group = (kt * 16) / group_size;
  const size_t sbase = static_cast<size_t>(group) * N32 + n;
  const float s = static_cast<float>(Bs[sbase]);
  const float z = (Bz != nullptr) ? static_cast<float>(Bz[sbase]) : 128.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int k = kbase + j;
    if (k < K) {
      B[static_cast<int64_t>(k) * n_cols + (n - n_start)] =
          static_cast<FType>((static_cast<int>(src[j]) - z) * s);
    }
  }
}

// ---------------------------------------------------------------------------
// Host-side launchers (C linkage: no torch types cross this boundary)
// ---------------------------------------------------------------------------

}  // namespace allspark_hip

using namespace allspark_hip;

extern "C" {

size_t allspark_hip_workspace_bytes(int M, int N, int splitk) {
  if (splitk <= 1) return 0;
  return static_cast<size_t>(splitk) * M * N * sizeof(float);
}

int allspark_hip_pick_splitk(int M, int N, int N32, int K, int sm_count) {
  const int mtile = pick_mtile(M);
  const int nblocks =
      ((M + mtile - 1) / mtile) * ((N32 + kNtile - 1) / kNtile);
  const int kt_total = K / kKTile;
  // Single-token decode is latency bound and benefits from more split-K
  // parallelism; larger batches already fill the machine and keep the split
  // count low so the reduction pass stays cheap.
  const int target = sm_count * (M <= 1 ? 8 : 3);
  int best = 1;
  for (int s = 1; s <= 8; ++s) {
    if (kt_total / s < 16) break;  // keep at least 16 k-tiles per split
    if (nblocks * s <= target) best = s;
  }
  return best;
}

void allspark_hip_launch(const void* A, const void* Bq, const void* Bs,
                         const void* Bz, void* C, void* ws, int M, int N,
                         int N32, int K, int splitk, int dtype, int out_fp32,
                         const void* bias, int bias32, int group_size,
                         void* stream,
                         uint32_t* ran) {
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  const int kt_total = K / kKTile;
  const int kt_per_split = (kt_total + splitk - 1) / splitk;
  const int grid_z = (kt_total + kt_per_split - 1) / kt_per_split;
  const int mtile = pick_mtile(M);
  dim3 grid((M + mtile - 1) / mtile, (N32 + kNtile - 1) / kNtile, grid_z);
  SM8x_GEMM_W8A16_Splitk_Params<f16_t, uint8_t> pf;
  SM8x_GEMM_W8A16_Splitk_Params<__bf16, uint8_t> pb;

#define ALLSPARK_FILL(P, FT)                                                  \
  do {                                                                        \
    (P).A_ptr = reinterpret_cast<const FT*>(A);                               \
    (P).B_ptr = reinterpret_cast<const uint8_t*>(Bq);                         \
    (P).B_scale_ptr = reinterpret_cast<const FT*>(Bs);                        \
    (P).B_zero_ptr = reinterpret_cast<const FT*>(Bz);                         \
    (P).C_ptr = reinterpret_cast<FT*>(C);                                     \
    (P).M = M;                                                                \
    (P).N = N;                                                                \
    (P).K = K;                                                                \
    (P).SplitK = grid_z;                                                      \
    (P).C_split_ptr = nullptr;                                                \
    (P).C_tmp_ptr = reinterpret_cast<float*>(ws);                             \
    (P).C32_ptr = out_fp32 ? reinterpret_cast<float*>(C) : nullptr;           \
    (P).red_count_ptr = nullptr;                                              \
    (P).N32 = N32;                                                            \
    (P).GroupSize = group_size;                                               \
    (P).C_bias_ptr = (bias);                                                  \
    (P).C_bias_f32 = (bias32);                                                \
  } while (0)

#define ALLSPARK_LAUNCH_MTILE(MT)                                             \
  do {                                                                        \
    if (dtype == 0) {                                                         \
      ALLSPARK_FILL(pf, f16_t);                                               \
      if (Bz == nullptr) {                                                    \
        cutlass_allspark_w8a16_kernel<f16_t, false, MT>                               \
            <<<grid, kBlock, 0, s>>>(pf, ran);                                \
      } else {                                                                \
        cutlass_allspark_w8a16_kernel<f16_t, true, MT>                                \
            <<<grid, kBlock, 0, s>>>(pf, ran);                                \
      }                                                                       \
    } else {                                                                  \
      ALLSPARK_FILL(pb, __bf16);                                              \
      if (Bz == nullptr) {                                                    \
        cutlass_allspark_w8a16_kernel<__bf16, false, MT>                              \
            <<<grid, kBlock, 0, s>>>(pb, ran);                                \
      } else {                                                                \
        cutlass_allspark_w8a16_kernel<__bf16, true, MT>                               \
            <<<grid, kBlock, 0, s>>>(pb, ran);                                \
      }                                                                       \
    }                                                                         \
  } while (0)
  if (mtile == 16) {
    ALLSPARK_LAUNCH_MTILE(16);
  } else if (mtile == 32) {
    ALLSPARK_LAUNCH_MTILE(32);
  } else {
    ALLSPARK_LAUNCH_MTILE(64);
  }
#undef ALLSPARK_LAUNCH_MTILE
#undef ALLSPARK_FILL

  if (grid_z > 1) {
    const int total = M * N;
    const int block = 256;
    const int rgrid = (total + block - 1) / block;
    if (out_fp32) {
      cutlass_splitk_reduce_kernel<float><<<rgrid, block, 0, s>>>(
          reinterpret_cast<const float*>(ws), reinterpret_cast<float*>(C), total,
          grid_z, total, N, bias, bias32);
    } else if (dtype == 0) {
      cutlass_splitk_reduce_kernel<f16_t><<<rgrid, block, 0, s>>>(
          reinterpret_cast<const float*>(ws), reinterpret_cast<f16_t*>(C), total,
          grid_z, total, N, bias, bias32);
    } else {
      cutlass_splitk_reduce_kernel<__bf16><<<rgrid, block, 0, s>>>(
          reinterpret_cast<const float*>(ws), reinterpret_cast<__bf16*>(C),
          total, grid_z, total, N, bias, bias32);
    }
  }
}

void allspark_hip_launch_repack(const void* B, const void* Bs, const void* Bz,
                                void* Bq_out, void* Bs_out, void* Bz_out, int K,
                                int N, int N32, int groups, int dtype,
                                void* stream) {
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  const int kt_total = K / kKTile;
  const int64_t total = static_cast<int64_t>(N32 / 32) * kt_total * 64;
  const int block = 256;
  const int grid = static_cast<int>((total + block - 1) / block);
  const int sgrid = (groups * N32 + block - 1) / block;

  cutlass_repack_kernel<<<grid, block, 0, s>>>(reinterpret_cast<const uint8_t*>(B),
                                       reinterpret_cast<uint8_t*>(Bq_out), K, N,
                                       N32, kt_total);

  // scale / zero stay in natural N order; pad the tail so the kernel can read
  // a full 32-column pair without branching. One row per N: AWQ -1 has a single
  // group over all of K, and GPTQ 8-bit is per-channel.
  if (dtype == 0) {
    cutlass_pad_scale_kernel<f16_t><<<sgrid, block, 0, s>>>(
        reinterpret_cast<const f16_t*>(Bs), reinterpret_cast<f16_t*>(Bs_out),
        N, N32, groups, f16_t(1.0f));
    if (Bz != nullptr) {
      cutlass_pad_scale_kernel<f16_t><<<sgrid, block, 0, s>>>(
          reinterpret_cast<const f16_t*>(Bz), reinterpret_cast<f16_t*>(Bz_out),
          N, N32, groups, f16_t(0.0f));
    }
  } else {
    cutlass_pad_scale_kernel<__bf16><<<sgrid, block, 0, s>>>(
        reinterpret_cast<const __bf16*>(Bs),
        reinterpret_cast<__bf16*>(Bs_out), N, N32, groups,
        static_cast<__bf16>(1.0f));
    if (Bz != nullptr) {
      cutlass_pad_scale_kernel<__bf16><<<sgrid, block, 0, s>>>(
          reinterpret_cast<const __bf16*>(Bz),
          reinterpret_cast<__bf16*>(Bz_out), N, N32, groups,
          static_cast<__bf16>(0.0f));
    }
  }
}

void allspark_hip_launch_unpack(const void* Bq, const void* Bs, const void* Bz,
                                void* B, int K, int N, int N32, int dtype,
                                int group_size, int n_start, int n_cols,
                                void* stream) {
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  const int kt_total = K / kKTile;
  const int pair_begin = n_start / 32;
  const int pair_count = (n_cols + 31) / 32;
  const int64_t total = static_cast<int64_t>(pair_count) * kt_total * 64;
  const int block = 256;
  const int grid = static_cast<int>((total + block - 1) / block);
  if (dtype == 0) {
    cutlass_unpack_kernel<f16_t><<<grid, block, 0, s>>>(
        reinterpret_cast<const uint8_t*>(Bq), reinterpret_cast<const f16_t*>(Bs),
        reinterpret_cast<const f16_t*>(Bz), reinterpret_cast<f16_t*>(B), K, N32,
        kt_total, group_size, pair_begin, pair_count, n_start, n_cols);
  } else {
    cutlass_unpack_kernel<__bf16><<<grid, block, 0, s>>>(
        reinterpret_cast<const uint8_t*>(Bq), reinterpret_cast<const __bf16*>(Bs),
        reinterpret_cast<const __bf16*>(Bz), reinterpret_cast<__bf16*>(B), K,
        N32, kt_total, group_size, pair_begin, pair_count, n_start, n_cols);
  }
}

}  // extern "C"
