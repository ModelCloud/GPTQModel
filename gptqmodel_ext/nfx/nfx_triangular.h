// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
/*
 * Fused NF12/NF28/NF57 decode + triangular solve.
 *
 * Included by nfx_device.cu (CUDA) and nfx_hip.cu (HIP) after the group
 * decoders, so the same kernel serves both backends. The triangular system A
 * arrives packed; the kernel decodes it into shared memory and solves
 * ``X = A^-1 B`` without materialising a dense global A. The right-hand side B
 * and the result X stay dense: B is the wide operand, and the solve writes X
 * once.
 *
 * NF28 (FP32) and NF57 (FP64) decode in their operand precision. NF12 stores
 * BF16, so its path decodes into FP32, solves in FP32, and rounds once to BF16
 * on output; BF16 arithmetic itself is never used.
 *
 * A is square and ``n * n`` is a whole number of eight-value groups. NF28/NF57
 * support n <= 32; NF12's codec requires K % 64 == 0, so its smallest square
 * system is 64x64 and its path supports n == 64. Lower/upper and unit/non-unit
 * diagonals are supported. Decoding is bit exact.
 */

#ifndef GPTQMODEL_NFX_TRIANGULAR_H
#define GPTQMODEL_NFX_TRIANGULAR_H

#include <c10/util/BFloat16.h>

#include <limits>
#include <type_traits>
#include <utility>

namespace {

constexpr int NFX_TRI_MAX_ROWS = 32;
constexpr int NFX_TRI12_MAX_ROWS = 64;
constexpr int NFX_TRI_THREADS = 128;
constexpr int NFX_TRI12_THREADS = 64;

constexpr int NF12_GROUP_BYTES = 12;
constexpr int NF12_MAX_EXP_BASE = 120;
constexpr int NF12_SUPER_ATOM_BYTES = 1536;
constexpr int NF12_PLANE_BYTES = 512;

inline void nfx_triangular_check() {
#if defined(__HIP_PLATFORM_AMD__)
  const hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "NFX triangular solve launch failed: ", hipGetErrorString(err));
#else
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NFX triangular solve launch failed: ", cudaGetErrorString(err));
#endif
}

template <typename Storage>
struct NfxTriTraits;

template <>
struct NfxTriTraits<float> {
  using compute_t = float;
  using bits_t = uint32_t;
  static constexpr int group_bytes = NF28_GROUP_BYTES;
  static constexpr int max_rows = NFX_TRI_MAX_ROWS;
  static constexpr int threads = NFX_TRI_THREADS;
  static constexpr int max_exp_base = NF28_MAX_EXP_BASE;

  NFX_DEVICE static void decode(const uint8_t* packed, int64_t /*packed_bytes*/, uint32_t exp_base,
                                NfxEscapes<uint32_t> escapes, int gid, int /*n*/,
                                compute_t* out) {
    uint32_t bits[NFX_GROUP];
    nfx_group28_fast(packed + static_cast<int64_t>(gid) * NF28_GROUP_BYTES, exp_base, escapes,
                     bits);
#pragma unroll
    for (int i = 0; i < NFX_GROUP; ++i) out[i] = __uint_as_float(bits[i]);
  }

  NFX_DEVICE static int slot(int gid, int k, int /*n*/) { return gid * NFX_GROUP + k; }

  // Reorder the two 16-byte stores by group id so each warp store spans all
  // eight 16-byte bank groups instead of only four.
  NFX_DEVICE static void store_group(float* sA, int gid, const float* values) {
    const float4 lo = make_float4(values[0], values[1], values[2], values[3]);
    const float4 hi = make_float4(values[4], values[5], values[6], values[7]);
    const bool swap = (gid & 4) != 0;
    float* dst = sA + gid * NFX_GROUP;
    float* first = dst + (swap ? 4 : 0);
    float* second = dst + (swap ? 0 : 4);
    *reinterpret_cast<float4*>(first) = swap ? hi : lo;
    *reinterpret_cast<float4*>(second) = swap ? lo : hi;
  }
};

template <>
struct NfxTriTraits<double> {
  using compute_t = double;
  using bits_t = uint64_t;
  static constexpr int group_bytes = NF57_GROUP_BYTES;
  static constexpr int max_rows = NFX_TRI_MAX_ROWS;
  static constexpr int threads = NFX_TRI_THREADS;
  static constexpr int max_exp_base = NF57_MAX_EXP_BASE;

  NFX_DEVICE static void decode(const uint8_t* packed, int64_t packed_bytes, uint32_t exp_base,
                                NfxEscapes<uint64_t> escapes, int gid, int /*n*/,
                                compute_t* out) {
    uint64_t bits[NFX_GROUP];
    nfx_group57_fast(packed + static_cast<int64_t>(gid) * NF57_GROUP_BYTES, packed, packed_bytes,
                     exp_base, escapes, bits);
#pragma unroll
    for (int i = 0; i < NFX_GROUP; ++i)
      out[i] = __longlong_as_double(static_cast<long long>(bits[i]));
  }

  NFX_DEVICE static int slot(int gid, int k, int /*n*/) { return gid * NFX_GROUP + k; }
};

template <>
struct NfxTriTraits<at::BFloat16> {
  using compute_t = float;
  using bits_t = uint16_t;
  static constexpr int group_bytes = NF12_GROUP_BYTES;
  static constexpr int max_rows = NFX_TRI12_MAX_ROWS;
  static constexpr int threads = NFX_TRI12_THREADS;
  static constexpr int max_exp_base = NF12_MAX_EXP_BASE;

  // A super atom holds four atoms x 32 lanes x 12 bytes: one 512-byte meta
  // plane followed by two 512-byte low planes. The group id order is
  // (super atom, atom j, lane); see gptqmodel_nfx.nf12.codec.encode.
  NFX_DEVICE static void decode(const uint8_t* packed, int64_t /*packed_bytes*/, uint32_t exp_base,
                                NfxEscapes<uint16_t> escapes, int gid, int /*n*/,
                                compute_t* out) {
    const int super_atom = gid / 128;
    const int within = gid % 128;
    const int atom = within / 32;
    const int lane = within % 32;
    const int64_t base = static_cast<int64_t>(super_atom) * NF12_SUPER_ATOM_BYTES;
    const uint8_t* meta = packed + base + lane * 16 + atom * 4;
    const uint8_t* low = packed + base + NF12_PLANE_BYTES + (atom >> 1) * NF12_PLANE_BYTES +
                         lane * 16 + (atom & 1) * 8;

    uint32_t bits[NFX_GROUP];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t high0 = (meta[i] & 0x87u) + exp_base;
      const uint32_t high1 = (((meta[i] << 1) & 0x80u) | ((meta[i] >> 3) & 0x07u)) + exp_base;
      bits[2 * i] = (high0 << 8) | low[2 * i];
      bits[2 * i + 1] = (high1 << 8) | low[2 * i + 1];
    }
    if ((meta[0] | meta[1] | meta[2] | meta[3]) == 0) {
      const uint32_t index = static_cast<uint32_t>(low[0]) |
                             (static_cast<uint32_t>(low[1]) << 8) |
                             (static_cast<uint32_t>(low[2]) << 16) |
                             (static_cast<uint32_t>(low[3]) << 24);
      if (index < escapes.rows) {
#pragma unroll
        for (int k = 0; k < NFX_GROUP; ++k)
          bits[k] = escapes.data[static_cast<uint64_t>(index) * NFX_GROUP + k];
      } else {
#pragma unroll
        for (int k = 0; k < NFX_GROUP; ++k) bits[k] = 0;
      }
    }
    // A BF16 value is the top 16 bits of the equivalent FP32 value, including
    // subnormals, signed zero, Inf and NaN payloads.
#pragma unroll
    for (int k = 0; k < NFX_GROUP; ++k) out[k] = __uint_as_float(bits[k] << 16);
  }

  // NF12 stores groups in the mma-fragment order produced by
  // gptqmodel_nfx.nf12.codec.to_groups:
  //   row = 16*nb + 8*rh + g, col = 64*kb + 16*j + 8*ch + 2*t + p.
  NFX_DEVICE static int slot(int gid, int k, int n) {
    const int t = gid & 3;
    const int g = (gid >> 2) & 7;
    const int j = (gid >> 5) & 3;
    const int kb_count = n / 64;
    const int kb = (gid >> 7) % kb_count;
    const int nb = gid / (128 * kb_count);
    const int ch = k >> 2;
    const int rh = (k >> 1) & 1;
    const int p = k & 1;
    const int row = 16 * nb + 8 * rh + g;
    const int col = 64 * kb + 16 * j + 8 * ch + 2 * t + p;
    return row * n + col;
  }
};

template <typename Storage>
struct NfxTriStorage;

template <>
struct NfxTriStorage<float> {
  static constexpr c10::ScalarType dtype = torch::kFloat32;
  static constexpr c10::ScalarType bits_dtype = torch::kInt32;
};

template <>
struct NfxTriStorage<double> {
  static constexpr c10::ScalarType dtype = torch::kFloat64;
  static constexpr c10::ScalarType bits_dtype = torch::kInt64;
};

template <>
struct NfxTriStorage<at::BFloat16> {
  static constexpr c10::ScalarType dtype = torch::kBFloat16;
  static constexpr c10::ScalarType bits_dtype = torch::kInt16;
};

// One lane owns one right-hand-side column; the solution column stays in
// shared memory, so the sweep needs no barrier. blockIdx.x tiles the columns.
template <typename Storage>
__global__ void cutlass_nfx_triangular_kernel(
    const uint8_t* __restrict__ packed, int64_t packed_bytes,
    NfxEscapes<typename NfxTriTraits<Storage>::bits_t> escapes, uint32_t exp_base,
    const Storage* __restrict__ B, Storage* __restrict__ X, int n, int cols, int upper,
    int unit_diagonal) {
  using traits = NfxTriTraits<Storage>;
  using T = typename traits::compute_t;
  extern __shared__ __align__(16) unsigned char nfx_tri_smem[];
  T* sA = reinterpret_cast<T*>(nfx_tri_smem);
  T* sR = sA + n * n;
  T* sX = sR + n;

  const int groups = n * n / NFX_GROUP;
  for (int g = threadIdx.x; g < groups; g += blockDim.x) {
    T values[NFX_GROUP];
    traits::decode(packed, packed_bytes, exp_base, escapes, g, n, values);
    if constexpr (std::is_same<Storage, float>::value) {
      traits::store_group(sA, g, values);
    } else {
#pragma unroll
      for (int k = 0; k < NFX_GROUP; ++k) sA[traits::slot(g, k, n)] = values[k];
    }
  }
  __syncthreads();

  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const T inverse = unit_diagonal ? T(1) : T(1) / sA[i * n + i];
    // Match the dense solver's direct divide for exceptional reciprocals.
    sR[i] = isfinite(inverse) && fabs(inverse) >= std::numeric_limits<T>::min() ? inverse : T(0);
  }
  __syncthreads();

  const int stride = blockDim.x;
  const int col = static_cast<int>(blockIdx.x) * stride + static_cast<int>(threadIdx.x);
  const bool active = col < cols;
  for (int i = 0; i < n; ++i)
    sX[i * stride + threadIdx.x] = active ? static_cast<T>(B[i * cols + col]) : static_cast<T>(0);

  if (upper) {
    for (int i = n - 1; i >= 0; --i) {
      T sum = static_cast<T>(0);
      for (int j = n - 1; j > i; --j) {
        sum = fma(sA[i * n + j], sX[j * stride + threadIdx.x], sum);
      }
      const T residual = sX[i * stride + threadIdx.x] - sum;
      const T inverse = sR[i];
      sX[i * stride + threadIdx.x] = inverse != T(0) ? residual * inverse : residual / sA[i * n + i];
    }
  } else {
    for (int i = 0; i < n; ++i) {
      T sum = static_cast<T>(0);
      for (int j = 0; j < i; ++j) {
        sum = fma(sA[i * n + j], sX[j * stride + threadIdx.x], sum);
      }
      const T residual = sX[i * stride + threadIdx.x] - sum;
      const T inverse = sR[i];
      sX[i * stride + threadIdx.x] = inverse != T(0) ? residual * inverse : residual / sA[i * n + i];
    }
  }

  if (active)
    for (int i = 0; i < n; ++i)
      X[i * cols + col] = static_cast<Storage>(sX[i * stride + threadIdx.x]);
}

template <typename Storage>
torch::Tensor nfx_triangular(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                             torch::Tensor rhs, bool upper, bool unit_diagonal) {
  using traits = NfxTriTraits<Storage>;
  using T = typename traits::compute_t;
  const auto dtype = NfxTriStorage<Storage>::dtype;
  const auto bits_dtype = NfxTriStorage<Storage>::bits_dtype;

  TORCH_CHECK(rhs.dim() == 2, "rhs must be [n, m], got ", rhs.dim(), " dimensions");
  const int64_t n = rhs.size(0);
  const int64_t cols = rhs.size(1);
  TORCH_CHECK(n >= 1 && n <= traits::max_rows, "triangular systems support 1..", traits::max_rows,
              " rows, got ", n);
  TORCH_CHECK((n * n) % NFX_GROUP == 0, "n * n must be a whole number of ", NFX_GROUP,
              "-value groups, got n=", n);
  if constexpr (std::is_same<Storage, at::BFloat16>::value) {
    TORCH_CHECK(n % 64 == 0, "NF12 square systems need n % 64 == 0, got ", n);
  }
  TORCH_CHECK(rhs.scalar_type() == dtype, "rhs dtype must match the codec");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
  TORCH_CHECK(escapes.scalar_type() == bits_dtype, "escapes dtype must match the codec");
  TORCH_CHECK(packed.is_cuda() && escapes.is_cuda() && rhs.is_cuda(),
              "the fused NFX solve requires a CUDA or ROCm device");
  TORCH_CHECK(packed.device() == rhs.device() && escapes.device() == rhs.device(),
              "packed, escapes and rhs must be on one device");
  TORCH_CHECK(packed.is_contiguous() && escapes.is_contiguous() && rhs.is_contiguous(),
              "packed, escapes and rhs must be contiguous");
  TORCH_CHECK(packed.numel() == n * n / NFX_GROUP * traits::group_bytes,
              "packed holds ", packed.numel(), " bytes, expected ",
              n * n / NFX_GROUP * traits::group_bytes, " for a ", n, "x", n, " system");
  TORCH_CHECK(escapes.dim() == 2 && escapes.size(1) == NFX_GROUP,
              "escapes must be [E, ", NFX_GROUP, "]");
  TORCH_CHECK(exp_base >= 0 && exp_base <= traits::max_exp_base, "exp_base must be in [0, ",
              traits::max_exp_base, "], got ", exp_base);

  auto out = torch::empty_like(rhs);
  if (cols == 0) return out;

  const c10::cuda::CUDAGuard guard(packed.device());
  const size_t shared =
      static_cast<size_t>(n * n + n + n * traits::threads) * sizeof(T);
  const int blocks = static_cast<int>((cols + traits::threads - 1) / traits::threads);
  using bits_t = typename traits::bits_t;
  const auto esc =
      NfxEscapes<bits_t>{reinterpret_cast<const bits_t*>(escapes.data_ptr()), escapes.size(0)};
  cutlass_nfx_triangular_kernel<Storage><<<blocks, traits::threads, shared,
                                   c10::cuda::getCurrentCUDAStream().stream()>>>(
      packed.data_ptr<uint8_t>(), packed.numel(), esc, static_cast<uint32_t>(exp_base),
      rhs.data_ptr<Storage>(), out.data_ptr<Storage>(), static_cast<int>(n), static_cast<int>(cols),
      upper ? 1 : 0, unit_diagonal ? 1 : 0);
  nfx_triangular_check();
  return out;
}

inline torch::Tensor nfx_triangular12(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                                      torch::Tensor rhs, bool upper, bool unit_diagonal) {
  return nfx_triangular<at::BFloat16>(std::move(packed), std::move(escapes), exp_base,
                                      std::move(rhs), upper, unit_diagonal);
}

inline torch::Tensor nfx_triangular28(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                                      torch::Tensor rhs, bool upper, bool unit_diagonal) {
  return nfx_triangular<float>(std::move(packed), std::move(escapes), exp_base, std::move(rhs),
                               upper, unit_diagonal);
}

inline torch::Tensor nfx_triangular57(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                                      torch::Tensor rhs, bool upper, bool unit_diagonal) {
  return nfx_triangular<double>(std::move(packed), std::move(escapes), exp_base, std::move(rhs),
                                upper, unit_diagonal);
}

}  // namespace

#endif  // GPTQMODEL_NFX_TRIANGULAR_H
