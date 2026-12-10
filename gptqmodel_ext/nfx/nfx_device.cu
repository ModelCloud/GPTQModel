// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Portable NF28/NF57 kernels for CUDA and HIP.
//
// The same translation unit compiles with nvcc and hipcc: it uses only kernel
// launch syntax, the CUDA-compatible runtime API that hipcc also provides, and
// no warp intrinsics, so a 64-wide AMD wavefront and a 32-wide NVIDIA warp run
// identical code.
//
// Both backends have native fp64, so NF57 inference accumulates in double
// precision rather than emulating it with fp32 limbs.

#include <torch/extension.h>

#include <cuda_runtime.h>

#include "nfx_format.h"

#define NFX_CHECK(call)                                                        \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    TORCH_CHECK(err__ == cudaSuccess, "NFX kernel launch failed: ",             \
                cudaGetErrorString(err__));                                    \
  } while (0)

namespace {

// ---------------------------------------------------------------------------
// Decode: one thread per eight-value group.

__global__ void decode28_kernel(const uint8_t* __restrict__ packed,
                                const uint32_t* __restrict__ escapes, uint32_t exp_base,
                                int64_t groups, int64_t groups_per_row, int64_t k,
                                float* __restrict__ out) {
  const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= groups) return;
  uint32_t bits[NFX_GROUP];
  nfx_decode_group28(packed + gid * NF28_GROUP_BYTES, exp_base, escapes, bits);
  const int64_t row = gid / groups_per_row;
  const int64_t col = (gid % groups_per_row) * NFX_GROUP;
  float* dst = out + row * k + col;
#pragma unroll
  for (int i = 0; i < NFX_GROUP; ++i) dst[i] = __uint_as_float(bits[i]);
}

__global__ void decode57_kernel(const uint8_t* __restrict__ packed,
                                const uint64_t* __restrict__ escapes, uint32_t exp_base,
                                int64_t groups, int64_t groups_per_row, int64_t k,
                                uint64_t* __restrict__ out) {
  const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= groups) return;
  uint64_t bits[NFX_GROUP];
  nfx_decode_group57(packed + gid * NF57_GROUP_BYTES, exp_base, escapes, bits);
  const int64_t row = gid / groups_per_row;
  const int64_t col = (gid % groups_per_row) * NFX_GROUP;
  uint64_t* dst = out + row * k + col;
#pragma unroll
  for (int i = 0; i < NFX_GROUP; ++i) dst[i] = bits[i];
}

// ---------------------------------------------------------------------------
// Tiled linear.  One block owns MT output rows of a single output column, so a
// weight group is decoded once and reused across the tile.  Threads stride the
// K axis one group at a time.

template <int MT>
__global__ void linear28_kernel(const float* __restrict__ x, const uint8_t* __restrict__ packed,
                                const uint32_t* __restrict__ escapes, uint32_t exp_base,
                                const float* __restrict__ bias, int64_t m_rows, int64_t n_cols,
                                int64_t k, float* __restrict__ out) {
  const int64_t tg = blockIdx.x;
  const int64_t n = tg % n_cols;
  const int64_t m0 = (tg / n_cols) * MT;
  const int tid = threadIdx.x;
  const int tgs = blockDim.x;
  const int64_t groups_per_row = k / NFX_GROUP;

  float acc[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j] = 0.0f;

  const uint8_t* wrow = packed + n * groups_per_row * NF28_GROUP_BYTES;
  for (int64_t g = tid; g < groups_per_row; g += tgs) {
    uint32_t bits[NFX_GROUP];
    nfx_decode_group28(wrow + g * NF28_GROUP_BYTES, exp_base, escapes, bits);
    const int64_t col = g * NFX_GROUP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      const int64_t m = m0 + j;
      if (m >= m_rows) break;
      const float* xr = x + m * k + col;
#pragma unroll
      for (int i = 0; i < NFX_GROUP; ++i) acc[j] = fmaf(xr[i], __uint_as_float(bits[i]), acc[j]);
    }
  }

  __shared__ float sh[MT][256];
#pragma unroll
  for (int j = 0; j < MT; ++j) sh[j][tid] = acc[j];
  __syncthreads();
  for (int s = tgs >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int j = 0; j < MT; ++j) sh[j][tid] += sh[j][tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      const int64_t m = m0 + j;
      if (m < m_rows) out[m * n_cols + n] = sh[j][0] + bias[n];
    }
  }
}

template <int MT>
__global__ void linear57_kernel(const double* __restrict__ x, const uint8_t* __restrict__ packed,
                                const uint64_t* __restrict__ escapes, uint32_t exp_base,
                                const double* __restrict__ bias, int64_t m_rows, int64_t n_cols,
                                int64_t k, double* __restrict__ out) {
  const int64_t tg = blockIdx.x;
  const int64_t n = tg % n_cols;
  const int64_t m0 = (tg / n_cols) * MT;
  const int tid = threadIdx.x;
  const int tgs = blockDim.x;
  const int64_t groups_per_row = k / NFX_GROUP;

  double acc[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j] = 0.0;

  const uint8_t* wrow = packed + n * groups_per_row * NF57_GROUP_BYTES;
  for (int64_t g = tid; g < groups_per_row; g += tgs) {
    uint64_t bits[NFX_GROUP];
    nfx_decode_group57(wrow + g * NF57_GROUP_BYTES, exp_base, escapes, bits);
    const int64_t col = g * NFX_GROUP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      const int64_t m = m0 + j;
      if (m >= m_rows) break;
      const double* xr = x + m * k + col;
#pragma unroll
      for (int i = 0; i < NFX_GROUP; ++i) acc[j] = fma(xr[i], __longlong_as_double((long long)bits[i]), acc[j]);
    }
  }

  __shared__ double sh[MT][256];
#pragma unroll
  for (int j = 0, e = MT; j < e; ++j) sh[j][tid] = acc[j];
  __syncthreads();
  for (int s = tgs >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int j = 0, e = MT; j < e; ++j) sh[j][tid] += sh[j][tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int j = 0, e = MT; j < e; ++j) {
      const int64_t m = m0 + j;
      if (m < m_rows) out[m * n_cols + n] = sh[j][0] + bias[n];
    }
  }
}

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

}  // namespace

torch::Tensor nfx_decode28(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base, int64_t n,
                           int64_t k) {
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == torch::kUInt8, "packed must be CUDA uint8");
  TORCH_CHECK(escapes.is_cuda() && escapes.scalar_type() == torch::kInt32, "escapes must be CUDA int32");
  auto out = torch::empty({n, k}, packed.options().dtype(torch::kFloat32));
  const int64_t groups = n * (k / NFX_GROUP);
  if (groups == 0) return out;
  const int threads = 256;
  const int blocks = (int)ceil_div(groups, threads);
  decode28_kernel<<<blocks, threads>>>(packed.data_ptr<uint8_t>(),
                                       reinterpret_cast<const uint32_t*>(escapes.data_ptr<int32_t>()),
                                       (uint32_t)exp_base, groups, k / NFX_GROUP, k,
                                       out.data_ptr<float>());
  NFX_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor nfx_decode57_bits(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                                int64_t n, int64_t k) {
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == torch::kUInt8, "packed must be CUDA uint8");
  TORCH_CHECK(escapes.is_cuda() && escapes.scalar_type() == torch::kInt64, "escapes must be CUDA int64");
  auto out = torch::empty({n, k}, packed.options().dtype(torch::kInt64));
  const int64_t groups = n * (k / NFX_GROUP);
  if (groups == 0) return out;
  const int threads = 256;
  const int blocks = (int)ceil_div(groups, threads);
  decode57_kernel<<<blocks, threads>>>(
      packed.data_ptr<uint8_t>(), reinterpret_cast<const uint64_t*>(escapes.data_ptr<int64_t>()),
      (uint32_t)exp_base, groups, k / NFX_GROUP, k,
      reinterpret_cast<uint64_t*>(out.data_ptr<int64_t>()));
  NFX_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor nfx_linear28(torch::Tensor x, torch::Tensor packed, torch::Tensor escapes,
                           int64_t exp_base, torch::Tensor bias, int64_t mtile) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32, "x must be CUDA float32");
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == torch::kUInt8, "packed must be CUDA uint8");
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32, "bias must be CUDA float32");
  const int64_t m_rows = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n_cols = packed.size(0);
  TORCH_CHECK(k % NFX_GROUP == 0, "K must be a multiple of 8");
  TORCH_CHECK(packed.size(1) == (k / NFX_GROUP) * NF28_GROUP_BYTES, "packed width does not match K");
  TORCH_CHECK(bias.size(0) == n_cols, "bias length must equal N");

  auto out = torch::empty({m_rows, n_cols}, x.options());
  if (m_rows == 0) return out;
  const int64_t blocks = ceil_div(m_rows, mtile) * n_cols;
  const int threads = 256;
  const auto* esc = reinterpret_cast<const uint32_t*>(escapes.data_ptr<int32_t>());
  switch (mtile) {
    case 4:
      linear28_kernel<4><<<(int)blocks, threads>>>(x.data_ptr<float>(), packed.data_ptr<uint8_t>(),
                                                   esc, (uint32_t)exp_base, bias.data_ptr<float>(),
                                                   m_rows, n_cols, k, out.data_ptr<float>());
      break;
    case 16:
      linear28_kernel<16><<<(int)blocks, threads>>>(x.data_ptr<float>(), packed.data_ptr<uint8_t>(),
                                                    esc, (uint32_t)exp_base, bias.data_ptr<float>(),
                                                    m_rows, n_cols, k, out.data_ptr<float>());
      break;
    default:
      linear28_kernel<8><<<(int)blocks, threads>>>(x.data_ptr<float>(), packed.data_ptr<uint8_t>(),
                                                   esc, (uint32_t)exp_base, bias.data_ptr<float>(),
                                                   m_rows, n_cols, k, out.data_ptr<float>());
      break;
  }
  NFX_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor nfx_linear57(torch::Tensor x, torch::Tensor packed, torch::Tensor escapes,
                           int64_t exp_base, torch::Tensor bias, int64_t mtile) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat64, "x must be CUDA float64");
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == torch::kUInt8, "packed must be CUDA uint8");
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat64, "bias must be CUDA float64");
  const int64_t m_rows = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n_cols = packed.size(0);
  TORCH_CHECK(k % NFX_GROUP == 0, "K must be a multiple of 8");
  TORCH_CHECK(packed.size(1) == (k / NFX_GROUP) * NF57_GROUP_BYTES, "packed width does not match K");
  TORCH_CHECK(bias.size(0) == n_cols, "bias length must equal N");

  auto out = torch::empty({m_rows, n_cols}, x.options());
  if (m_rows == 0) return out;
  const int64_t blocks = ceil_div(m_rows, mtile) * n_cols;
  const int threads = 256;
  const auto* esc = reinterpret_cast<const uint64_t*>(escapes.data_ptr<int64_t>());
  switch (mtile) {
    case 4:
      linear57_kernel<4><<<(int)blocks, threads>>>(x.data_ptr<double>(), packed.data_ptr<uint8_t>(),
                                                   esc, (uint32_t)exp_base, bias.data_ptr<double>(),
                                                   m_rows, n_cols, k, out.data_ptr<double>());
      break;
    case 16:
      linear57_kernel<16><<<(int)blocks, threads>>>(x.data_ptr<double>(), packed.data_ptr<uint8_t>(),
                                                    esc, (uint32_t)exp_base, bias.data_ptr<double>(),
                                                    m_rows, n_cols, k, out.data_ptr<double>());
      break;
    default:
      linear57_kernel<8><<<(int)blocks, threads>>>(x.data_ptr<double>(), packed.data_ptr<uint8_t>(),
                                                   esc, (uint32_t)exp_base,
                                                   bias.data_ptr<double>(), m_rows, n_cols, k,
                                                   out.data_ptr<double>());
      break;
  }
  NFX_CHECK(cudaGetLastError());
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode28", &nfx_decode28, "Decode NF28 to float32");
  m.def("decode57_bits", &nfx_decode57_bits, "Decode NF57 to raw uint64 bits");
  m.def("linear28", &nfx_linear28, "NF28 fp32 linear");
  m.def("linear57", &nfx_linear57, "NF57 fp64 linear");
}
