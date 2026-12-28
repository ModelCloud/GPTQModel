// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Portable NF28/NF57 kernels for CUDA and HIP.
//
// The same translation unit compiles with nvcc and hipcc: it uses only kernel
// launch syntax, the CUDA-compatible runtime API that hipcc also provides, and
// guards the 32-lane CUDA GEMV specialization on HIP builds.
//
// Both backends have native fp64, so NF57 inference accumulates in double
// precision rather than emulating it with fp32 limbs.

#include <torch/extension.h>
#include <optional>

#include <cuda_runtime.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "nfx_gpu_checks.h"

#define NFX_CHECK(call)                                                        \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    TORCH_CHECK(err__ == cudaSuccess, "NFX kernel launch failed: ",             \
                cudaGetErrorString(err__));                                    \
  } while (0)

namespace {

// ---------------------------------------------------------------------------
// Fast group bit extraction.
//
// ``nfx_format.h`` unpacks one bit at a time, which is exact but costs
// 5 + 23 (NF28) or 5 + 52 (NF57) iterations per value.  The helpers below read
// aligned 32/64-bit words and shift; they produce the same MSB-first bit
// layout with a handful of instructions per value.  The format header itself
// is untouched.

NFX_DEVICE uint32_t nfx_bits32(const uint32_t* w, uint32_t bit, uint32_t width) {
  const uint32_t i = bit >> 5;
  const uint32_t s = bit & 31u;
  uint64_t v = (uint64_t)w[i] >> s;
  if (s + width > 32u) v |= (uint64_t)w[i + 1] << (32u - s);
  // The stream stores each field MSB first, so the shifted word holds the
  // field bit-reversed; undo that with a single BREV.
  return __brev((uint32_t)(v & ((1u << width) - 1u))) >> (32u - width);
}

NFX_DEVICE uint64_t nfx_bits64w(const uint32_t* w, uint32_t bit, uint32_t width) {
  const uint32_t i = bit >> 5;
  const uint32_t s = bit & 31u;
  uint64_t v = (uint64_t)w[i] >> s;
  if (s + width > 32u) v |= (uint64_t)w[i + 1] << (32u - s);
  if (s + width > 64u) v |= (uint64_t)w[i + 2] << (64u - s);
  v &= ((width >= 64u) ? ~0ull : ((1ull << width) - 1ull));
  return __brevll(v) >> (64u - width);
}

// NF28 groups are 28 bytes, so every group start is 4-byte aligned and seven
// words cover the group exactly.
NFX_DEVICE void nfx_group28_fast(const uint8_t* __restrict__ g, uint32_t exp_base,
                                 NfxEscapes<uint32_t> escapes, uint32_t* out8) {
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

// NF57 groups are 57 bytes, so the group start is generally not 8-byte
// aligned.  Load a 4-byte-aligned 60-byte window that contains the group; the
// last partial window uses byte loads.
NFX_DEVICE void nfx_group57_fast(const uint8_t* __restrict__ g,
                                 const uint8_t* __restrict__ packed, int64_t total_bytes, uint32_t exp_base,
                                 NfxEscapes<uint64_t> escapes, uint64_t* out8) {
  const int64_t off = (int64_t)(g - packed);
  const int64_t woff = off & ~(int64_t)3;
  if (total_bytes - woff < 60) {
    nfx_decode_group57(g, exp_base, escapes, out8);
    return;
  }
  const uint32_t* w = reinterpret_cast<const uint32_t*>(packed + woff);
  const uint32_t bit0 = (uint32_t)(off - woff) * 8u;
  uint64_t meta[NFX_GROUP];
  uint64_t mant[NFX_GROUP];
  bool escaped = true;
#pragma unroll
  for (int i = 0; i < NFX_GROUP; ++i) {
    meta[i] = nfx_bits64w(w, bit0 + (uint32_t)(5 * i), 5u);
    mant[i] = nfx_bits64w(w, bit0 + (uint32_t)(40 + 52 * i), 52u);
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
// Decode: one thread per eight-value group.  The group index is exactly the
// output offset in eight-value units, so no row/column division is needed and
// the eight results become two 16-byte stores (NF28) or four (NF57).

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
                                int64_t groups, uint64_t* __restrict__ out) {
  const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= groups) return;
  uint64_t bits[NFX_GROUP];
  const uint8_t* gp = packed + gid * NF57_GROUP_BYTES;
  nfx_group57_fast(gp, packed, groups * NF57_GROUP_BYTES, exp_base, escapes, bits);
  uint4* dst = reinterpret_cast<uint4*>(out + gid * NFX_GROUP);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint64_t lo = bits[2 * i];
    const uint64_t hi = bits[2 * i + 1];
    dst[i] = make_uint4((uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi, (uint32_t)(hi >> 32));
  }
}

// Generic fallback for tiny buffers where the aligned NF57 window would run
// past the allocation.
__global__ void cutlass_decode57_generic_kernel(const uint8_t* __restrict__ packed,
                                        NfxEscapes<uint64_t> escapes, uint32_t exp_base,
                                        int64_t groups, uint64_t* __restrict__ out) {
  const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= groups) return;
  uint64_t bits[NFX_GROUP];
  nfx_decode_group57(packed + gid * NF57_GROUP_BYTES, exp_base, escapes, bits);
  uint4* dst = reinterpret_cast<uint4*>(out + gid * NFX_GROUP);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint64_t lo = bits[2 * i];
    const uint64_t hi = bits[2 * i + 1];
    dst[i] = make_uint4((uint32_t)lo, (uint32_t)(lo >> 32), (uint32_t)hi, (uint32_t)(hi >> 32));
  }
}

// ---------------------------------------------------------------------------
// A packed finite dot product can have a nonfinite native intermediate.
// Each exact product is an integer multiple of 2**-2148. Products have
// magnitude below 2**2048, so 67 words cover all int64_t-sized reductions
// and their bias with a sign bit to spare. Only the recovery path uses them.
struct NfxExactDot {
  static constexpr int words = 67;
  static constexpr int unit_exponent = -2148;
  uint64_t sum[words] = {};

  NFX_DEVICE void add_word(int index, uint64_t value, bool negative) {
    while (value != 0 && index < words) {
      const uint64_t previous = sum[index];
      sum[index] = negative ? previous - value : previous + value;
      value = negative ? previous < value : sum[index] < previous;
      ++index;
    }
  }

  NFX_DEVICE void add_product(double a, double b) {
    const uint64_t ab = __double_as_longlong(a);
    const uint64_t bb = __double_as_longlong(b);
    const int ae = (ab >> 52) & 0x7ff;
    const int be = (bb >> 52) & 0x7ff;
    const uint64_t mask = (uint64_t{1} << 52) - 1;
    const uint64_t am = (ab & mask) | (uint64_t{ae != 0} << 52);
    const uint64_t bm = (bb & mask) | (uint64_t{be != 0} << 52);
    if (am == 0 || bm == 0) return;

    // Normal significands start at exponent (exp_field - 1075).
    // A subnormal uses the same shift as the first normal exponent.
    const int position = (ae == 0 ? 1 : ae) + (be == 0 ? 1 : be) - 2;
    const int index = position / 64;
    const int shift = position % 64;
    const uint64_t lo = am * bm;
    const uint64_t hi = __umul64hi(am, bm);
    const bool negative = (ab ^ bb) >> 63;
    add_word(index, lo << shift, negative);
    if (shift == 0) {
      add_word(index + 1, hi, negative);
    } else {
      add_word(index + 1, (hi << shift) | (lo >> (64 - shift)), negative);
      add_word(index + 2, hi >> (64 - shift), negative);
    }
  }

  template <typename T>
  NFX_DEVICE T rounded() {
    const bool negative = sum[words - 1] >> 63;
    if (negative) {
      uint64_t carry = 1;
      for (int i = 0; i < words; ++i) {
        sum[i] = ~sum[i] + carry;
        carry = carry && sum[i] == 0;
      }
    }

    int high = words - 1;
    while (high >= 0 && sum[high] == 0) --high;
    if (high < 0) return T{0};
    const int msb = high * 64 + 63 - __clzll(sum[high]);
    constexpr int fraction_bits = sizeof(T) == sizeof(float) ? 23 : 52;
    constexpr int min_subnormal = sizeof(T) == sizeof(float) ? -149 : -1074;
    const int shift = max(msb - fraction_bits, min_subnormal - unit_exponent);
    const int word = shift / 64;
    const int bit = shift % 64;
    uint64_t significant = sum[word] >> bit;
    if (bit > 0 && word < high) significant |= sum[word + 1] << (64 - bit);
    const int round_word = (shift - 1) / 64;
    const uint64_t round_bit = uint64_t{1} << ((shift - 1) % 64);
    if (sum[round_word] & round_bit) {
      bool sticky = (sum[round_word] & (round_bit - 1)) != 0;
      for (int i = 0; i < round_word && !sticky; ++i) sticky = sum[i] != 0;
      significant += sticky || (significant & 1u);
    }
    const double magnitude = ldexp(static_cast<double>(significant), shift + unit_exponent);
    return static_cast<T>(negative ? -magnitude : magnitude);
  }
};

template <typename T, typename Esc>
__device__ __noinline__ T recover_finite_dot(const T* input, const uint8_t* row,
                                            NfxEscapes<Esc> escapes, uint32_t exp_base,
                                            int64_t groups, T bias, T original) {
  if (!isfinite(bias)) return original;
  NfxExactDot dot;
  for (int64_t group = 0; group < groups; ++group) {
    Esc bits[NFX_GROUP];
    if constexpr (sizeof(T) == sizeof(float)) {
      nfx_group28_fast(row + group * NF28_GROUP_BYTES, exp_base, escapes, bits);
    } else {
      nfx_decode_group57(row + group * NF57_GROUP_BYTES, exp_base, escapes, bits);
    }
    for (int lane = 0; lane < NFX_GROUP; ++lane) {
      const double a = input[group * NFX_GROUP + lane];
      double w;
      if constexpr (sizeof(T) == sizeof(float)) {
        w = __uint_as_float(bits[lane]);
      } else {
        w = __longlong_as_double(static_cast<long long>(bits[lane]));
      }
      if (!isfinite(a) || !isfinite(w)) return original;
      dot.add_product(a, w);
    }
  }
  dot.add_product(bias, 1.0);
  return dot.rounded<T>();
}

template <typename T, typename Esc>
NFX_DEVICE T finish_dot(T dot, T bias, const T* input, const uint8_t* row,
                       NfxEscapes<Esc> escapes, uint32_t exp_base, int64_t groups) {
  const T result = dot + bias;
  return isfinite(result) ? result : recover_finite_dot(input, row, escapes, exp_base, groups, bias, result);
}

#if !defined(__HIP_PLATFORM_AMD__)
// One lane handles one encoded group, so a 512-thread block covers K=4096.
__global__ void cutlass_gemv28_4096_kernel(const float* x, const uint8_t* packed,
                                   NfxEscapes<uint32_t> escapes, uint32_t exp_base,
                                   const float* bias, float* out) {
  const int group = threadIdx.x;
  const int64_t n = blockIdx.x;
  const uint8_t* src = packed + (n * 512 + group) * NF28_GROUP_BYTES;
  uint32_t bits[NFX_GROUP];
  nfx_group28_fast(src, exp_base, escapes, bits);

  const float4* xv = reinterpret_cast<const float4*>(x + group * NFX_GROUP);
  const float4 a = xv[0], b = xv[1];
  const float values[NFX_GROUP] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < NFX_GROUP; ++i) sum = fmaf(values[i], __uint_as_float(bits[i]), sum);
#pragma unroll
  for (int step = 16; step > 0; step >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, step);

  __shared__ float partial[16];
  if ((group & 31) == 0) partial[group / 32] = sum;
  __syncthreads();
  if (group == 0) {
    float total = partial[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) total += partial[i];
    out[n] = finish_dot(total, bias ? bias[n] : 0.0f, x, packed + n * 512 * NF28_GROUP_BYTES,
                        escapes, exp_base, 512);
  }
}
#endif

// Tiled linear.  One block owns MT output rows of a single output column, so a
// weight group is decoded once and reused across the tile.  Threads stride the
// K axis one group at a time.

template <int MT>
__global__ void cutlass_linear28_kernel(const float* __restrict__ x, const uint8_t* __restrict__ packed,
                                NfxEscapes<uint32_t> escapes, uint32_t exp_base,
                                const float* __restrict__ bias, int64_t m_rows, int64_t n_cols,
                                int64_t k, float* __restrict__ out) {
  const int64_t tg = blockIdx.x;
  const int64_t n = tg % n_cols;
  const int64_t m0 = (tg / n_cols) * MT;
  const int tid = threadIdx.x;
  const int tgs = blockDim.x;
  const int64_t groups_per_row = k / NFX_GROUP;
  const bool full = (m0 + MT) <= m_rows;

  float acc[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j] = 0.0f;

  const uint8_t* wrow = packed + n * groups_per_row * NF28_GROUP_BYTES;
  for (int64_t g = tid; g < groups_per_row; g += tgs) {
    uint32_t bits[NFX_GROUP];
    nfx_group28_fast(wrow + g * NF28_GROUP_BYTES, exp_base, escapes, bits);
    const int64_t col = g * NFX_GROUP;
    if (full) {
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        const float4* xr = reinterpret_cast<const float4*>(x + (m0 + j) * k + col);
        const float4 a0 = xr[0];
        const float4 a1 = xr[1];
        const float xv[NFX_GROUP] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int i = 0; i < NFX_GROUP; ++i) acc[j] = fmaf(xv[i], __uint_as_float(bits[i]), acc[j]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < MT; ++j) {
        if (m0 + j >= m_rows) break;
        const float4* xr = reinterpret_cast<const float4*>(x + (m0 + j) * k + col);
        const float4 a0 = xr[0];
        const float4 a1 = xr[1];
        const float xv[NFX_GROUP] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int i = 0; i < NFX_GROUP; ++i) acc[j] = fmaf(xv[i], __uint_as_float(bits[i]), acc[j]);
      }
    }
  }

  extern __shared__ float shf[];
#pragma unroll
  for (int j = 0; j < MT; ++j) shf[j * tgs + tid] = acc[j];
  __syncthreads();
  for (int s = tgs >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int j = 0; j < MT; ++j) shf[j * tgs + tid] += shf[j * tgs + tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      const int64_t m = m0 + j;
      if (m < m_rows) {
        out[m * n_cols + n] = finish_dot(shf[j * tgs], bias ? bias[n] : 0.0f, x + m * k,
                                                wrow, escapes, exp_base, groups_per_row);
      }
    }
  }
}

template <int MT, bool FAST>
__global__ void cutlass_linear57_kernel(const double* __restrict__ x, const uint8_t* __restrict__ packed,
                                NfxEscapes<uint64_t> escapes, uint32_t exp_base,
                                const double* __restrict__ bias,
                                int64_t m_rows, int64_t n_cols, int64_t k,
                                double* __restrict__ out) {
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
    const uint8_t* gp = wrow + g * NF57_GROUP_BYTES;
    if (FAST) {
      nfx_group57_fast(gp, packed, n_cols * groups_per_row * NF57_GROUP_BYTES, exp_base, escapes, bits);
    } else {
      nfx_decode_group57(gp, exp_base, escapes, bits);
    }
    const int64_t col = g * NFX_GROUP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      if (m0 + j >= m_rows) break;
      const double2* xr = reinterpret_cast<const double2*>(x + (m0 + j) * k + col);
      const double2 a0 = xr[0];
      const double2 a1 = xr[1];
      const double2 a2 = xr[2];
      const double2 a3 = xr[3];
      acc[j] = fma(a0.x, __longlong_as_double((long long)bits[0]), acc[j]);
      acc[j] = fma(a0.y, __longlong_as_double((long long)bits[1]), acc[j]);
      acc[j] = fma(a1.x, __longlong_as_double((long long)bits[2]), acc[j]);
      acc[j] = fma(a1.y, __longlong_as_double((long long)bits[3]), acc[j]);
      acc[j] = fma(a2.x, __longlong_as_double((long long)bits[4]), acc[j]);
      acc[j] = fma(a2.y, __longlong_as_double((long long)bits[5]), acc[j]);
      acc[j] = fma(a3.x, __longlong_as_double((long long)bits[6]), acc[j]);
      acc[j] = fma(a3.y, __longlong_as_double((long long)bits[7]), acc[j]);
    }
  }

  extern __shared__ double shd[];
#pragma unroll
  for (int j = 0; j < MT; ++j) shd[j * tgs + tid] = acc[j];
  __syncthreads();
  for (int s = tgs >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (int j = 0; j < MT; ++j) shd[j * tgs + tid] += shd[j * tgs + tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      const int64_t m = m0 + j;
      if (m < m_rows) {
        out[m * n_cols + n] = finish_dot(shd[j * tgs], bias ? bias[n] : 0.0, x + m * k,
                                                wrow, escapes, exp_base, groups_per_row);
      }
    }
  }
}

inline int64_t ceil_div(int64_t a, int64_t b) { return a / b + (a % b != 0); }

}  // namespace

torch::Tensor nfx_decode28(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base, int64_t n,
                           int64_t k, int64_t threads) {
  check_weight(packed, escapes, exp_base, n, k, NF28_GROUP_BYTES, 4);
  TORCH_CHECK(threads > 0 && threads <= 1024, "threads must be in (0, 1024]");
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out = torch::empty({n, k}, packed.options().dtype(torch::kFloat32));
  const int64_t groups = n * (k / NFX_GROUP);
  if (groups == 0) return out;
  const int blocks = checked_blocks(ceil_div(groups, threads));
  cutlass_decode28_kernel<<<blocks, (int)threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
      packed.data_ptr<uint8_t>(), NfxEscapes<uint32_t>{reinterpret_cast<const uint32_t*>(escapes.data_ptr<int32_t>()), escapes.size(0)},
      (uint32_t)exp_base, groups, out.data_ptr<float>());
  NFX_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor nfx_decode57_bits(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                                int64_t n, int64_t k, int64_t threads) {
  check_weight(packed, escapes, exp_base, n, k, NF57_GROUP_BYTES, 4);
  TORCH_CHECK(threads > 0 && threads <= 1024, "threads must be in (0, 1024]");
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out = torch::empty({n, k}, packed.options().dtype(torch::kInt64));
  const int64_t groups = n * (k / NFX_GROUP);
  if (groups == 0) return out;
  const int blocks = checked_blocks(ceil_div(groups, threads));
  const int64_t total_bytes = packed.numel();
  auto* dst = reinterpret_cast<uint64_t*>(out.data_ptr<int64_t>());
  if (total_bytes >= 64) {
    cutlass_decode57_kernel<<<blocks, (int)threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        packed.data_ptr<uint8_t>(), NfxEscapes<uint64_t>{reinterpret_cast<const uint64_t*>(escapes.data_ptr<int64_t>()), escapes.size(0)},
        (uint32_t)exp_base, groups, dst);
  } else {
    cutlass_decode57_generic_kernel<<<blocks, (int)threads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        packed.data_ptr<uint8_t>(), NfxEscapes<uint64_t>{reinterpret_cast<const uint64_t*>(escapes.data_ptr<int64_t>()), escapes.size(0)},
        (uint32_t)exp_base, groups, dst);
  }
  NFX_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor nfx_linear28(torch::Tensor x, torch::Tensor packed, torch::Tensor escapes,
                           int64_t exp_base, std::optional<torch::Tensor> bias, int64_t mtile,
                           std::optional<int64_t> requested_threads) {
  check_linear(x, packed, bias, torch::kFloat32);
  const int64_t m_rows = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n_cols = packed.size(0);
  const bool short_gemv = m_rows == 1 && mtile == 8 && k == 4096;
  const int64_t threads = requested_threads.value_or(short_gemv ? 64 : 128);
  check_weight(packed, escapes, exp_base, n_cols, k, NF28_GROUP_BYTES, 4);
  TORCH_CHECK(mtile == 4 || mtile == 8 || mtile == 16 || mtile == 32, "unsupported mtile");
  TORCH_CHECK(threads >= 32 && threads <= 1024 && (threads & (threads - 1)) == 0,
              "threads must be a power of two in [32, 1024]");
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out = torch::empty({m_rows, n_cols}, x.options());
  if (out.numel() == 0) return out;
  if (k == 0) return bias ? out.copy_(*bias) : out.zero_();
  const int64_t blocks = ceil_div(m_rows, mtile) * n_cols;
  const auto esc = NfxEscapes<uint32_t>{reinterpret_cast<const uint32_t*>(escapes.data_ptr<int32_t>()), escapes.size(0)};
  const auto* xp = x.data_ptr<float>();
  const auto* pp = packed.data_ptr<uint8_t>();
  const auto* bp = bias ? bias->data_ptr<float>() : nullptr;
  auto* op = out.data_ptr<float>();
#if !defined(__HIP_PLATFORM_AMD__)
  if (short_gemv && n_cols == 4096 && !requested_threads.has_value()) {
    cutlass_gemv28_4096_kernel<<<checked_blocks(n_cols), 512, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        xp, pp, esc, (uint32_t)exp_base, bp, op);
    NFX_CHECK(cudaGetLastError());
    return out;
  }
#endif
#define NFX_L28(MT)                                                                          \
  do {                                                                                       \
    const size_t shmem = (size_t)(MT) * (size_t)threads * sizeof(float);                     \
    TORCH_CHECK(shmem <= 48u * 1024u, "MT x threads exceeds the 48 KiB shared limit");       \
    cutlass_linear28_kernel<MT><<<checked_blocks(blocks), (int)threads, shmem, c10::cuda::getCurrentCUDAStream().stream()>>>(xp, pp, esc,                   \
                                                              (uint32_t)exp_base, bp, m_rows, \
                                                              n_cols, k, op);                \
  } while (0)
  if (mtile == 4) {
    NFX_L28(4);
  } else if (mtile == 16) {
    NFX_L28(16);
  } else if (mtile == 32) {
    NFX_L28(32);
  } else {
    NFX_L28(8);
  }
#undef NFX_L28
  NFX_CHECK(cudaGetLastError());
  return out;
}

torch::Tensor nfx_linear57(torch::Tensor x, torch::Tensor packed, torch::Tensor escapes,
                           int64_t exp_base, std::optional<torch::Tensor> bias, int64_t mtile,
                           std::optional<int64_t> requested_threads) {
  check_linear(x, packed, bias, torch::kFloat64);
  const int64_t m_rows = x.size(0);
  const int64_t k = x.size(1);
  const int64_t n_cols = packed.size(0);
  // Two eight-weight groups per thread for the measured GEMV widths.
  const bool tuned_gemv = m_rows == 1 && mtile == 8 && (k == 4096 || k == 8192);
  const int64_t threads = requested_threads.value_or(tuned_gemv ? k / (2 * NFX_GROUP) : 128);
  check_weight(packed, escapes, exp_base, n_cols, k, NF57_GROUP_BYTES, 4);
  TORCH_CHECK(mtile == 4 || mtile == 8 || mtile == 16, "unsupported mtile");
  TORCH_CHECK(threads >= 32 && threads <= 1024 && (threads & (threads - 1)) == 0,
              "threads must be a power of two in [32, 1024]");
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out = torch::empty({m_rows, n_cols}, x.options());
  if (out.numel() == 0) return out;
  if (k == 0) return bias ? out.copy_(*bias) : out.zero_();
  const int64_t blocks = ceil_div(m_rows, mtile) * n_cols;
  const int64_t total_bytes = packed.numel();
  const auto esc = NfxEscapes<uint64_t>{reinterpret_cast<const uint64_t*>(escapes.data_ptr<int64_t>()), escapes.size(0)};
  const auto* xp = x.data_ptr<double>();
  const auto* pp = packed.data_ptr<uint8_t>();
  const auto* bp = bias ? bias->data_ptr<double>() : nullptr;
  auto* op = out.data_ptr<double>();
#define NFX_L57(MT, FAST)                                                                        \
  do {                                                                                           \
    const size_t shmem = (size_t)(MT) * (size_t)threads * sizeof(double);                        \
    TORCH_CHECK(shmem <= 48u * 1024u, "MT x threads exceeds the 48 KiB shared limit");           \
    cutlass_linear57_kernel<MT, FAST><<<checked_blocks(blocks), (int)threads, shmem, c10::cuda::getCurrentCUDAStream().stream()>>>(                             \
        xp, pp, esc, (uint32_t)exp_base, bp, m_rows, n_cols, k, op);                              \
  } while (0)
  if (total_bytes >= 64) {
    if (mtile == 4) {
      NFX_L57(4, true);
    } else if (mtile == 16) {
      NFX_L57(16, true);
    } else {
      NFX_L57(8, true);
    }
  } else {
    if (mtile == 4) {
      NFX_L57(4, false);
    } else if (mtile == 16) {
      NFX_L57(16, false);
    } else {
      NFX_L57(8, false);
    }
  }
#undef NFX_L57
  NFX_CHECK(cudaGetLastError());
  return out;
}

#if !defined(__HIP_PLATFORM_AMD__)
#include "nfx_tiled_gemv.h"
#endif

#include "nfx_triangular.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if !defined(__HIP_PLATFORM_AMD__)
  m.def("tiled28_gemv", &nfx_tiled28_gemv, "Single-row tiled NF28 projection");
#endif
  m.def("decode28", &nfx_decode28, "Decode NF28 to float32", py::arg("packed"), py::arg("escapes"),
        py::arg("exp_base"), py::arg("n"), py::arg("k"), py::arg("threads") = 256);
  m.def("decode57_bits", &nfx_decode57_bits, "Decode NF57 to raw uint64 bits", py::arg("packed"),
        py::arg("escapes"), py::arg("exp_base"), py::arg("n"), py::arg("k"),
        py::arg("threads") = 256);
  m.def("linear28", &nfx_linear28, "NF28 fp32 linear", py::arg("x"), py::arg("packed"),
        py::arg("escapes"), py::arg("exp_base"), py::arg("bias"), py::arg("mtile"),
        py::arg("threads") = py::none());
  m.def("linear57", &nfx_linear57, "NF57 fp64 linear", py::arg("x"), py::arg("packed"),
        py::arg("escapes"), py::arg("exp_base"), py::arg("bias"), py::arg("mtile"),
        py::arg("threads") = py::none());
  m.def("triangular28", &nfx_triangular28, "Fused NF28 decode + triangular solve",
        py::arg("packed"), py::arg("escapes"), py::arg("exp_base"), py::arg("rhs"),
        py::arg("upper") = false, py::arg("unit_diagonal") = false);
  m.def("triangular57", &nfx_triangular57, "Fused NF57 decode + triangular solve",
        py::arg("packed"), py::arg("escapes"), py::arg("exp_base"), py::arg("rhs"),
        py::arg("upper") = false, py::arg("unit_diagonal") = false);
  m.def("triangular12", &nfx_triangular12, "Fused NF12 decode + triangular solve",
        py::arg("packed"), py::arg("escapes"), py::arg("exp_base"), py::arg("rhs"),
        py::arg("upper") = false, py::arg("unit_diagonal") = false);
}
