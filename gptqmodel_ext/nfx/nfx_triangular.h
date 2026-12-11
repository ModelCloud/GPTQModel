// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
/*
 * Fused NF28/NF57 decode + triangular solve.
 *
 * Included by nfx_device.cu (CUDA) and nfx_hip.cu (HIP) after the group
 * decoders, so the same kernel serves both backends. The triangular system A
 * arrives packed; the kernel decodes it into shared memory and solves
 * ``X = A^-1 B`` without materialising a dense global A. The right-hand side B
 * and the result X stay dense: B is the wide operand, and the solve writes X
 * once.
 *
 * A is square with ``n <= 32`` and ``n * n`` a whole number of eight-value
 * groups (the codec packs a matrix row-major). Lower/upper and unit/non-unit
 * diagonals are supported. Decoding is bit exact, so the arithmetic is the
 * same as decoding first and calling the dense kernel.
 */

#ifndef GPTQMODEL_NFX_TRIANGULAR_H
#define GPTQMODEL_NFX_TRIANGULAR_H

#include <type_traits>
#include <utility>

namespace {

constexpr int NFX_TRI_MAX_ROWS = 32;
constexpr int NFX_TRI_THREADS = 128;

inline void nfx_triangular_check() {
#if defined(__HIP_PLATFORM_AMD__)
  const hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, "NFX triangular solve launch failed: ", hipGetErrorString(err));
#else
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NFX triangular solve launch failed: ", cudaGetErrorString(err));
#endif
}

template <typename T>
struct NfxTriTraits;

template <>
struct NfxTriTraits<float> {
  using bits_t = uint32_t;
  static constexpr int group_bytes = NF28_GROUP_BYTES;

  NFX_DEVICE static void decode(const uint8_t* g, const uint8_t* /*packed*/, int64_t /*total_bytes*/,
                                uint32_t exp_base, NfxEscapes<uint32_t> escapes, float* out) {
    uint32_t bits[NFX_GROUP];
    nfx_group28_fast(g, exp_base, escapes, bits);
#pragma unroll
    for (int i = 0; i < NFX_GROUP; ++i) out[i] = __uint_as_float(bits[i]);
  }
};

template <>
struct NfxTriTraits<double> {
  using bits_t = uint64_t;
  static constexpr int group_bytes = NF57_GROUP_BYTES;

  NFX_DEVICE static void decode(const uint8_t* g, const uint8_t* packed, int64_t total_bytes,
                                uint32_t exp_base, NfxEscapes<uint64_t> escapes, double* out) {
    uint64_t bits[NFX_GROUP];
    nfx_group57_fast(g, packed, total_bytes, exp_base, escapes, bits);
#pragma unroll
    for (int i = 0; i < NFX_GROUP; ++i) out[i] = __longlong_as_double(static_cast<long long>(bits[i]));
  }
};

// One lane owns one right-hand-side column; the solution column stays in
// shared memory, so the sweep needs no barrier. blockIdx.x tiles the columns.
template <typename T>
__global__ void nfx_triangular_kernel(const uint8_t* __restrict__ packed, int64_t packed_bytes,
                                      NfxEscapes<typename NfxTriTraits<T>::bits_t> escapes,
                                      uint32_t exp_base, const T* __restrict__ B,
                                      T* __restrict__ X, int n, int cols, int upper,
                                      int unit_diagonal) {
  extern __shared__ __align__(16) unsigned char nfx_tri_smem[];
  T* sA = reinterpret_cast<T*>(nfx_tri_smem);
  T* sR = sA + n * n;
  T* sX = sR + n;

  const int groups = n * n / NFX_GROUP;
  for (int g = threadIdx.x; g < groups; g += blockDim.x) {
    T values[NFX_GROUP];
    NfxTriTraits<T>::decode(packed + static_cast<int64_t>(g) * NfxTriTraits<T>::group_bytes,
                            packed, packed_bytes, exp_base, escapes, values);
    const int base = g * NFX_GROUP;
#pragma unroll
    for (int k = 0; k < NFX_GROUP; ++k) sA[base + k] = values[k];
  }
  __syncthreads();

  if (unit_diagonal)
    for (int i = threadIdx.x; i < n; i += blockDim.x) sA[i * n + i] = static_cast<T>(1);
  if (threadIdx.x == 0)
    for (int i = 0; i < n; ++i) sR[i] = static_cast<T>(1) / sA[i * n + i];
  __syncthreads();

  const int stride = blockDim.x;
  const int col = static_cast<int>(blockIdx.x) * stride + static_cast<int>(threadIdx.x);
  const bool active = col < cols;
  for (int i = 0; i < n; ++i)
    sX[i * stride + threadIdx.x] = active ? B[i * cols + col] : static_cast<T>(0);

  if (upper) {
    for (int i = n - 1; i >= 0; --i) {
      T sum = static_cast<T>(0);
      for (int j = i + 1; j < n; ++j) sum += sA[i * n + j] * sX[j * stride + threadIdx.x];
      sX[i * stride + threadIdx.x] = (sX[i * stride + threadIdx.x] - sum) * sR[i];
    }
  } else {
    for (int i = 0; i < n; ++i) {
      T sum = static_cast<T>(0);
      for (int j = 0; j < i; ++j) sum += sA[i * n + j] * sX[j * stride + threadIdx.x];
      sX[i * stride + threadIdx.x] = (sX[i * stride + threadIdx.x] - sum) * sR[i];
    }
  }

  if (active)
    for (int i = 0; i < n; ++i) X[i * cols + col] = sX[i * stride + threadIdx.x];
}

template <typename T>
torch::Tensor nfx_triangular(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                             torch::Tensor rhs, bool upper, bool unit_diagonal) {
  constexpr bool is_double = std::is_same<T, double>::value;
  const auto dtype = is_double ? torch::kFloat64 : torch::kFloat32;
  const auto bits_dtype = is_double ? torch::kInt64 : torch::kInt32;
  const int64_t group_bytes = is_double ? NF57_GROUP_BYTES : NF28_GROUP_BYTES;
  const int64_t max_exp_base = is_double ? NF57_MAX_EXP_BASE : NF28_MAX_EXP_BASE;

  TORCH_CHECK(rhs.dim() == 2, "rhs must be [n, m], got ", rhs.dim(), " dimensions");
  const int64_t n = rhs.size(0);
  const int64_t cols = rhs.size(1);
  TORCH_CHECK(n >= 1 && n <= NFX_TRI_MAX_ROWS, "triangular systems support 1..", NFX_TRI_MAX_ROWS,
              " rows, got ", n);
  TORCH_CHECK((n * n) % NFX_GROUP == 0, "n * n must be a whole number of ", NFX_GROUP,
              "-value groups, got n=", n);
  TORCH_CHECK(rhs.scalar_type() == dtype, "rhs dtype must match the codec");
  TORCH_CHECK(packed.scalar_type() == torch::kUInt8, "packed must be uint8");
  TORCH_CHECK(escapes.scalar_type() == bits_dtype, "escapes dtype must match the codec");
  TORCH_CHECK(packed.is_cuda() && escapes.is_cuda() && rhs.is_cuda(),
              "the fused NFX solve requires a CUDA or ROCm device");
  TORCH_CHECK(packed.device() == rhs.device() && escapes.device() == rhs.device(),
              "packed, escapes and rhs must be on one device");
  TORCH_CHECK(packed.is_contiguous() && escapes.is_contiguous() && rhs.is_contiguous(),
              "packed, escapes and rhs must be contiguous");
  TORCH_CHECK(packed.numel() == n * n / NFX_GROUP * group_bytes,
              "packed holds ", packed.numel(), " bytes, expected ",
              n * n / NFX_GROUP * group_bytes, " for a ", n, "x", n, " system");
  TORCH_CHECK(escapes.dim() == 2 && escapes.size(1) == NFX_GROUP,
              "escapes must be [E, ", NFX_GROUP, "]");
  TORCH_CHECK(exp_base >= 0 && exp_base <= max_exp_base, "exp_base must be in [0, ", max_exp_base,
              "], got ", exp_base);

  auto out = torch::empty_like(rhs);
  if (cols == 0) return out;

  const c10::cuda::CUDAGuard guard(packed.device());
  const size_t shared =
      static_cast<size_t>(n * n + n + n * NFX_TRI_THREADS) * sizeof(T);
  const int blocks = static_cast<int>((cols + NFX_TRI_THREADS - 1) / NFX_TRI_THREADS);
  using bits_t = typename NfxTriTraits<T>::bits_t;
  const auto esc =
      NfxEscapes<bits_t>{reinterpret_cast<const bits_t*>(escapes.data_ptr()), escapes.size(0)};
  nfx_triangular_kernel<T><<<blocks, NFX_TRI_THREADS, shared,
                             c10::cuda::getCurrentCUDAStream().stream()>>>(
      packed.data_ptr<uint8_t>(), packed.numel(), esc, static_cast<uint32_t>(exp_base),
      rhs.data_ptr<T>(), out.data_ptr<T>(), static_cast<int>(n), static_cast<int>(cols),
      upper ? 1 : 0, unit_diagonal ? 1 : 0);
  nfx_triangular_check();
  return out;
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
