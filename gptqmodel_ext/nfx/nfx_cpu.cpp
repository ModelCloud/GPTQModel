// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Portable AVX-512 NF28/NF57 kernels for x86-64 CPUs.
//
// Only explicitly targeted functions use AVX-512.
//
// Decode walks one eight-value group per iteration and writes eight contiguous
// values.  Linear uses the tiled scheme from gptqmodel_nfx.mlx: one work item
// owns MT output rows of a single output column, so each weight group is
// decoded once and reused across the tile.

#include <torch/extension.h>
#include <ATen/Parallel.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <optional>
#include <type_traits>
#include <vector>

#if defined(__GNUC__) && !defined(__CUDACC__) && !defined(__HIPCC__)
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif
#include "nfx_format.h"
#if defined(__GNUC__) && !defined(__CUDACC__) && !defined(__HIPCC__)
#undef __device__
#undef __forceinline__
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

template <class T>
inline T bias_at(const T* bias, int64_t index) {
  return bias != nullptr ? bias[index] : T{0};
}


#if defined(__x86_64__) || defined(__i386__)
#define NFX_X86 1
#else
#define NFX_X86 0
#endif

constexpr int64_t kMetaBytes = NFX_META_BYTES;

bool cpu_has_avx512() {
#if NFX_X86
  static const bool has = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
  }();
  return has;
#else
  return false;
#endif
}

bool cpu_has_vbmi() {
#if NFX_X86
  return cpu_has_avx512() && __builtin_cpu_supports("fma") &&
         __builtin_cpu_supports("gfni") && __builtin_cpu_supports("avx512vbmi");
#else
  return false;
#endif
}

inline uint64_t load_le64_impl(const uint8_t* p) {
  return static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8) |
         (static_cast<uint64_t>(p[2]) << 16) | (static_cast<uint64_t>(p[3]) << 24) |
         (static_cast<uint64_t>(p[4]) << 32) | (static_cast<uint64_t>(p[5]) << 40) |
         (static_cast<uint64_t>(p[6]) << 48) | (static_cast<uint64_t>(p[7]) << 56);
}

// Read ``width`` bits at ``bit_off`` from a little-endian byte stream, touching
// only the bytes that hold the field.  Mantissa fields can end a few bytes
// before the group end, so a fixed 8-byte load would read past the tensor.
inline uint64_t load_bits_le_impl(const uint8_t* base, uint32_t bit_off, uint32_t width) {
  const uint32_t byte = bit_off >> 3;
  const uint32_t shift = bit_off & 7;
  const uint32_t nbytes = (shift + width + 7) >> 3;
  uint64_t word = 0;
  for (uint32_t k = 0; k < nbytes; ++k) word |= static_cast<uint64_t>(base[byte + k]) << (8 * k);
  return (word >> shift) & ((1ull << width) - 1ull);
}

// Helpers for the x86 vector decoder.
inline uint64_t load_u64_fast(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

struct Rev8Table {
  uint8_t v[256];
};

constexpr Rev8Table make_rev8_table() {
  Rev8Table table{};
  for (int i = 0; i < 256; ++i) {
    uint8_t r = 0;
    for (int b = 0; b < 8; ++b) r = static_cast<uint8_t>(r | (((i >> b) & 1) << (7 - b)));
    table.v[i] = r;
  }
  return table;
}

inline constexpr Rev8Table kRev8 = make_rev8_table();

inline uint64_t reverse64_fast(uint64_t v) {
  return (static_cast<uint64_t>(kRev8.v[(v >> (8 * 0)) & 0xFF]) << 56) |
         (static_cast<uint64_t>(kRev8.v[(v >> (8 * 1)) & 0xFF]) << 48) |
         (static_cast<uint64_t>(kRev8.v[(v >> (8 * 2)) & 0xFF]) << 40) |
         (static_cast<uint64_t>(kRev8.v[(v >> (8 * 3)) & 0xFF]) << 32) |
         (static_cast<uint64_t>(kRev8.v[(v >> (8 * 4)) & 0xFF]) << 24) |
         (static_cast<uint64_t>(kRev8.v[(v >> (8 * 5)) & 0xFF]) << 16) |
         (static_cast<uint64_t>(kRev8.v[(v >> (8 * 6)) & 0xFF]) << 8) |
         static_cast<uint64_t>(kRev8.v[(v >> (8 * 7)) & 0xFF]);
}

inline uint64_t reverse_bits_scalar(uint64_t v, uint32_t width) {
  uint64_t r = 0;
  for (uint32_t i = 0; i < width; ++i) {
    r = (r << 1) | (v & 1u);
    v >>= 1;
  }
  return r;
}

inline uint64_t load_field_scalar(const uint8_t* base, uint32_t bit_off, uint32_t width) {
  return reverse_bits_scalar(load_bits_le_impl(base, bit_off, width), width);
}

inline void load_meta_scalar(const uint8_t* group, uint32_t* meta, bool& escaped) {
  const uint64_t word = load_le64_impl(group);
  escaped = true;
  for (int i = 0; i < NFX_GROUP; ++i) {
    meta[i] = static_cast<uint32_t>(reverse_bits_scalar((word >> (5 * i)) & 0x1Fu, 5));
    if (meta[i] != 0u) escaped = false;
  }
}

inline uint32_t escape_index(const uint8_t* group) {
  return static_cast<uint32_t>(group[kMetaBytes]) |
         (static_cast<uint32_t>(group[kMetaBytes + 1]) << 8) |
         (static_cast<uint32_t>(group[kMetaBytes + 2]) << 16) |
         (static_cast<uint32_t>(group[kMetaBytes + 3]) << 24);
}

inline float bits_to_float(uint32_t bits) {
  union {
    uint32_t u;
    float f;
  } value;
  value.u = bits;
  return value.f;
}

inline double bits_to_double(uint64_t bits) {
  union {
    uint64_t u;
    double d;
  } value;
  value.u = bits;
  return value.d;
}

// Decode one NF28 group to eight float32 bit patterns (scalar).
void decode_group28_scalar(const uint8_t* group, uint32_t exp_base, const int32_t* escapes,
                           float* out) {
  uint32_t meta[NFX_GROUP];
  bool escaped = false;
  load_meta_scalar(group, meta, escaped);
  if (escaped) {
    const int32_t* row = escapes + static_cast<size_t>(escape_index(group)) * NFX_GROUP;
    for (int i = 0; i < NFX_GROUP; ++i) out[i] = bits_to_float(static_cast<uint32_t>(row[i]));
    return;
  }
  for (int i = 0; i < NFX_GROUP; ++i) {
    const uint32_t bit_off = static_cast<uint32_t>(i) * NF28_MANTISSA_BITS;
    const uint32_t mant = static_cast<uint32_t>(load_field_scalar(group + kMetaBytes, bit_off, 23));
    const uint32_t sign = meta[i] >> NFX_DELTA_BITS;
    const uint32_t offset = meta[i] & ((1u << NFX_DELTA_BITS) - 1u);
    const uint32_t exponent = 2u * exp_base + offset;
    const uint32_t bits = (sign << (NF28_TOTAL_BITS - 1)) | (exponent << NF28_MANTISSA_BITS) | mant;
    out[i] = bits_to_float(bits);
  }
}

// Decode one NF57 group to eight float64 bit patterns (scalar).
void decode_group57_scalar(const uint8_t* group, uint32_t exp_base, const int64_t* escapes,
                           int64_t* out) {
  uint32_t meta[NFX_GROUP];
  bool escaped = false;
  load_meta_scalar(group, meta, escaped);
  if (escaped) {
    const int64_t* row = escapes + static_cast<size_t>(escape_index(group)) * NFX_GROUP;
    for (int i = 0; i < NFX_GROUP; ++i) out[i] = row[i];
    return;
  }
  for (int i = 0; i < NFX_GROUP; ++i) {
    const uint32_t bit_off = static_cast<uint32_t>(i) * NF57_MANTISSA_BITS;
    const uint64_t mant = load_field_scalar(group + kMetaBytes, bit_off, 52);
    const uint64_t sign = meta[i] >> NFX_DELTA_BITS;
    const uint64_t offset = meta[i] & ((1u << NFX_DELTA_BITS) - 1u);
    const uint64_t exponent = 2ull * exp_base + offset;
    out[i] = static_cast<int64_t>((sign << (NF57_TOTAL_BITS - 1)) | (exponent << NF57_MANTISSA_BITS) | mant);
  }
}

#if NFX_X86
#define NFX_AVX512 __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl")))

// After reversing the bits in each packed byte, each field is a big-endian
// bit string. Gather its bytes in little-endian lane order, then shift away
// the trailing bits from the next field.
#define NFX_VBMI __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vbmi,gfni,fma")))

template <int Width, int LaneBytes, int PlaneOffset, bool Pair>
constexpr std::array<uint8_t, 64> field_bytes() {
  std::array<uint8_t, 64> indices{};
  for (int lane = 0; lane < NFX_GROUP; ++lane) {
    int end = (Width * (lane + 1) - 1) / 8;
    for (int i = 0; i < LaneBytes; ++i)
      indices[lane * LaneBytes + i] = (PlaneOffset + end - i) & 63;
  }
  if constexpr (Pair) {
    for (int i = 0; i < 32; ++i) indices[32 + i] = (indices[i] + NF28_GROUP_BYTES) & 63;
  }
  return indices;
}

template <int Width, class T>
constexpr auto field_shifts() {
  std::array<T, 64 / sizeof(T)> shifts{};
  for (size_t lane = 0; lane < shifts.size(); ++lane)
    shifts[lane] = (8 - Width * (lane % NFX_GROUP + 1) % 8) % 8;
  return shifts;
}

template <bool Pair = false, class T>
NFX_VBMI inline __m512i unpack_vbmi(const uint8_t* group, uint32_t base, const T* escapes,
                                    int64_t escape_rows, int& invalid) {
  constexpr int width = sizeof(T) == 4 ? 23 : 52;
  constexpr int bytes = (Pair ? 2 : 1) * (kMetaBytes + width);
  constexpr uint64_t meta_mask = (1ull << 40) - 1;
  if constexpr (Pair) {
    static_assert(sizeof(T) == 4);
    if (!(load_u64_fast(group) & meta_mask) || !(load_u64_fast(group + NF28_GROUP_BYTES) & meta_mask)) {
      const auto lo = unpack_vbmi<false>(group, base, escapes, escape_rows, invalid);
      const auto hi = unpack_vbmi<false>(group + NF28_GROUP_BYTES, base, escapes, escape_rows, invalid);
      return _mm512_inserti64x4(lo, _mm512_castsi512_si256(hi), 1);
    }
  } else if (!(load_u64_fast(group) & meta_mask)) {
    const uint32_t index = escape_index(group);
    if (index >= escape_rows) {
      invalid = 1;
      return _mm512_setzero_si512();
    }
    const auto* row = escapes + static_cast<size_t>(index) * NFX_GROUP;
    return _mm512_maskz_loadu_epi8(sizeof(T) == 4 ? 0xffffffffull : ~0ull, row);
  }
  const __m512i raw = _mm512_maskz_loadu_epi8((1ull << bytes) - 1, group);
  const __m512i reversed = _mm512_gf2p8affine_epi64_epi8(raw, _mm512_set1_epi64(0x8040201008040201ull), 0);
  static constexpr auto meta_bytes = field_bytes<5, sizeof(T), 0, Pair>();
  static constexpr auto mant_bytes = field_bytes<width, sizeof(T), kMetaBytes, Pair>();
  static constexpr auto meta_shifts = field_shifts<5, T>();
  static constexpr auto mant_shifts = field_shifts<width, T>();
  const auto meta = _mm512_permutexvar_epi8(_mm512_loadu_si512(meta_bytes.data()), reversed);
  const auto mant = _mm512_permutexvar_epi8(_mm512_loadu_si512(mant_bytes.data()), reversed);
  if constexpr (sizeof(T) == 4) {
    const auto m = _mm512_srlv_epi32(meta, _mm512_loadu_si512(meta_shifts.data()));
    const auto f = _mm512_srlv_epi32(mant, _mm512_loadu_si512(mant_shifts.data()));
    const auto sign = _mm512_slli_epi32(_mm512_and_si512(m, _mm512_set1_epi32(16)), 27);
    const auto exp = _mm512_add_epi32(_mm512_set1_epi32(2 * base), _mm512_and_si512(m, _mm512_set1_epi32(15)));
    const auto fraction = _mm512_and_si512(f, _mm512_set1_epi32(0x7fffff));
    return _mm512_or_si512(sign, _mm512_or_si512(_mm512_slli_epi32(exp, 23), fraction));
  } else {
    const auto m = _mm512_srlv_epi64(meta, _mm512_loadu_si512(meta_shifts.data()));
    const auto f = _mm512_srlv_epi64(mant, _mm512_loadu_si512(mant_shifts.data()));
    const auto sign = _mm512_slli_epi64(_mm512_and_si512(m, _mm512_set1_epi64(16)), 59);
    const auto exp = _mm512_add_epi64(_mm512_set1_epi64(2 * base), _mm512_and_si512(m, _mm512_set1_epi64(15)));
    const auto fraction = _mm512_and_si512(f, _mm512_set1_epi64((1ull << 52) - 1));
    return _mm512_or_si512(sign, _mm512_or_si512(_mm512_slli_epi64(exp, 52), fraction));
  }
}

template <class T, class Out>
NFX_VBMI void decode_vbmi(const uint8_t* src, uint32_t base, const T* esc, Out* dst, int64_t groups,
                          int64_t escape_rows) {
  constexpr int stride = sizeof(T) == 4 ? NF28_GROUP_BYTES : NF57_GROUP_BYTES;
  int invalid = 0;
#pragma omp parallel for schedule(static) reduction(|:invalid) if(groups >= 8192)
  for (int64_t g = 0; g < groups; ++g) {
    const auto bits = unpack_vbmi(src + stride * g, base, esc, escape_rows, invalid);
    _mm512_mask_storeu_epi8(dst + NFX_GROUP * g, sizeof(T) == 4 ? 0xffffffffull : ~0ull, bits);
  }
  TORCH_CHECK(!invalid, "escape index out of bounds");
}

template <class T, class Out>
NFX_VBMI void gemv_rows(const Out* x, const uint8_t* packed, const T* esc, uint32_t base,
                       const Out* bias, int64_t k, Out* out, int64_t escape_rows,
                        int64_t start, int64_t end) {
  constexpr int stride = sizeof(T) == 4 ? NF28_GROUP_BYTES : NF57_GROUP_BYTES;
  const int64_t groups = k / NFX_GROUP;
  int invalid = 0;
  for (int64_t row = start; row < end; ++row) {
    const uint8_t* w = packed + row * groups * stride;
    if constexpr (sizeof(T) == 4) {
      __m512 acc = _mm512_setzero_ps();
      int64_t g = 0;
      for (; g + 1 < groups; g += 2) {
        const auto weight = _mm512_castsi512_ps(unpack_vbmi<true>(w + g * stride, base, esc, escape_rows, invalid));
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + g * NFX_GROUP), weight, acc);
      }
      if (g < groups) {
        const auto bits = unpack_vbmi(w + g * stride, base, esc, escape_rows, invalid);
        acc = _mm512_mask3_fmadd_ps(_mm512_maskz_loadu_ps(0xff, x + g * NFX_GROUP),
                                    _mm512_castsi512_ps(bits), acc, 0xff);
      }
      out[row] = _mm512_reduce_add_ps(acc) + bias_at(bias, row);
    } else {
      __m512d acc = _mm512_setzero_pd();
      for (int64_t g = 0; g < groups; ++g) {
        auto bits = unpack_vbmi(w + g * stride, base, esc, escape_rows, invalid);
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(x + g * NFX_GROUP), _mm512_castsi512_pd(bits), acc);
      }
      out[row] = _mm512_reduce_add_pd(acc) + bias_at(bias, row);
    }
  }
  TORCH_CHECK(!invalid, "escape index out of bounds");
}

template <class T, class Out>
void gemv_vbmi(const Out* x, const uint8_t* packed, const T* esc, uint32_t base, const Out* bias,
               int64_t n, int64_t k, Out* out, int64_t escape_rows) {
  at::parallel_for(0, n, 1, [&](int64_t start, int64_t end) {
    gemv_rows(x, packed, esc, base, bias, k, out, escape_rows, start, end);
  });
}

// Transpose eight groups into a K-major panel. Each microkernel loads adjacent
// output channels as one vector and broadcasts a single activation per row.
NFX_VBMI inline void transpose_groups(const __m512i (&bits)[8], double* dst, int stride) {
  __m512d pairs[8], quads[8];
  for (int j = 0; j < 8; j += 2) {
    const auto a = _mm512_castsi512_pd(bits[j]);
    const auto b = _mm512_castsi512_pd(bits[j + 1]);
    pairs[j] = _mm512_unpacklo_pd(a, b);
    pairs[j + 1] = _mm512_unpackhi_pd(a, b);
  }
  for (int j = 0; j < 8; j += 4) {
    quads[j] = _mm512_shuffle_f64x2(pairs[j], pairs[j + 2], 0x44);
    quads[j + 1] = _mm512_shuffle_f64x2(pairs[j + 1], pairs[j + 3], 0x44);
    quads[j + 2] = _mm512_shuffle_f64x2(pairs[j], pairs[j + 2], 0xee);
    quads[j + 3] = _mm512_shuffle_f64x2(pairs[j + 1], pairs[j + 3], 0xee);
  }
  for (int j = 0; j < 4; ++j) {
    const int pos = (j / 2) * 4 + j % 2;
    _mm512_storeu_pd(dst + pos * stride, _mm512_shuffle_f64x2(quads[j], quads[j + 4], 0x88));
    _mm512_storeu_pd(dst + (pos + 2) * stride, _mm512_shuffle_f64x2(quads[j], quads[j + 4], 0xdd));
  }
}

NFX_VBMI inline void transpose_groups(const __m512i (&bits)[8], float* dst, int stride) {
  __m256 pairs[8], quads[8];
  for (int j = 0; j < 8; j += 2) {
    const auto a = _mm256_castsi256_ps(_mm512_castsi512_si256(bits[j]));
    const auto b = _mm256_castsi256_ps(_mm512_castsi512_si256(bits[j + 1]));
    pairs[j] = _mm256_unpacklo_ps(a, b);
    pairs[j + 1] = _mm256_unpackhi_ps(a, b);
  }
  for (int j = 0; j < 8; j += 4) {
    quads[j] = _mm256_shuffle_ps(pairs[j], pairs[j + 2], 0x44);
    quads[j + 1] = _mm256_shuffle_ps(pairs[j], pairs[j + 2], 0xee);
    quads[j + 2] = _mm256_shuffle_ps(pairs[j + 1], pairs[j + 3], 0x44);
    quads[j + 3] = _mm256_shuffle_ps(pairs[j + 1], pairs[j + 3], 0xee);
  }
  for (int j = 0; j < 4; ++j) {
    _mm256_storeu_ps(dst + j * stride, _mm256_permute2f128_ps(quads[j], quads[j + 4], 0x20));
    _mm256_storeu_ps(dst + (j + 4) * stride, _mm256_permute2f128_ps(quads[j], quads[j + 4], 0x31));
  }
}

NFX_VBMI inline __m512d broadcast(double x) { return _mm512_set1_pd(x); }
NFX_VBMI inline __m512 broadcast(float x) { return _mm512_set1_ps(x); }
NFX_VBMI inline __m512d madd(__m512d a, __m512d b, __m512d c) { return _mm512_fmadd_pd(a, b, c); }
NFX_VBMI inline __m512 madd(__m512 a, __m512 b, __m512 c) { return _mm512_fmadd_ps(a, b, c); }

template <int Rows, class Out>
NFX_VBMI inline void multiply_panel(const Out* x, int64_t k, const Out* weight,
                                    int64_t cols, Out* partial, bool first) {
  constexpr int lanes = 64 / sizeof(Out), width = lanes * 4;
  using Vec = decltype(broadcast(Out{}));
  Vec acc[Rows][4]{};
  for (int64_t col = 0; col < cols; ++col) {
    Vec vectors[4];
    std::memcpy(vectors, weight + col * width, sizeof(vectors));
    for (int r = 0; r < Rows; ++r) {
      const auto act = broadcast(x[r * k + col]);
      for (int v = 0; v < 4; ++v) acc[r][v] = madd(act, vectors[v], acc[r][v]);
    }
  }
  // Sum each K block independently to limit rounding error on long reductions.
  if (!first) {
    for (int r = 0; r < Rows; ++r) {
      for (int v = 0; v < 4; ++v) {
        Vec prev;
        std::memcpy(&prev, partial + r * width + v * lanes, sizeof(prev));
        acc[r][v] += prev;
      }
    }
  }
  std::memcpy(partial, acc, sizeof(acc));
}

template <class T, class Out>
NFX_VBMI void prefill_panels(const Out* x, const uint8_t* packed, const T* escapes, int64_t escape_rows,
                             uint32_t base, const Out* bias, Out* output, int64_t m, int64_t n,
                             int64_t k, int64_t start, int64_t end) {
  constexpr int width = 4 * 64 / sizeof(Out);
  constexpr int stride = sizeof(T) == 4 ? NF28_GROUP_BYTES : NF57_GROUP_BYTES;
  const int64_t block = std::min<int64_t>(k, sizeof(Out) == 4 ? 256 : 512);
  const int64_t row_bytes = k / NFX_GROUP * stride;
  // Bound each worker's partial to 1024 rows; tile order preserves every
  // row's K-block accumulation and bias rounding.
  const int64_t tile_rows = std::min<int64_t>(m, 1024);
  std::vector<Out> weight(block * width), partial(tile_rows * width);
  int invalid = 0;
  for (int64_t tile_start = 0; tile_start < m; tile_start += tile_rows) {
    const int64_t tile_m = std::min(tile_rows, m - tile_start);
    for (int64_t panel = start; panel < end; ++panel) {
      const int64_t first_row = panel * width;
      const int rows = std::min<int64_t>(n - first_row, width);
      for (int64_t col = 0; col < k; col += block) {
        const int64_t cols = std::min(k - col, block);
        for (int r = 0; r < rows; r += 8) {
          const int live = std::min(8, rows - r);
          for (int64_t p = 0; p < cols; p += NFX_GROUP) {
            __m512i bits[8]{};
            const auto* src = packed + (first_row + r) * row_bytes + (col + p) / NFX_GROUP * stride;
            for (int j = 0; j < live; ++j)
              bits[j] = unpack_vbmi(src + j * row_bytes, base, escapes, escape_rows, invalid);
            transpose_groups(bits, weight.data() + p * width + r, width);
          }
        }
        int64_t i = 0;
        for (; i + 6 <= tile_m; i += 6)
          multiply_panel<6>(x + (tile_start + i) * k + col, k, weight.data(), cols,
                            partial.data() + i * width, col == 0);
        for (; i < tile_m; ++i)
          multiply_panel<1>(x + (tile_start + i) * k + col, k, weight.data(), cols,
                            partial.data() + i * width, col == 0);
      }
      for (int64_t i = 0; i < tile_m; ++i)
        for (int j = 0; j < rows; ++j)
          output[(tile_start + i) * n + first_row + j] = partial[i * width + j] + bias_at(bias, first_row + j);
    }
  }
  TORCH_CHECK(!invalid, "escape index out of bounds");
}

template <class T, class Out>
void prefill_vbmi(const torch::Tensor& x, const torch::Tensor& packed, const torch::Tensor& escapes,
                  uint32_t base, const Out* bias, torch::Tensor& out) {
  constexpr int width = 4 * 64 / sizeof(Out);
  const int64_t n = packed.size(0);
  at::parallel_for(0, 1 + (n - 1) / width, 1, [&](int64_t start, int64_t end) {
    prefill_panels(x.data_ptr<Out>(), packed.data_ptr<uint8_t>(), escapes.data_ptr<T>(), escapes.size(0),
                   base, bias, out.data_ptr<Out>(), x.size(0), n, x.size(1), start, end);
  });
}

// Bit unpacking stays scalar (it is a serial bit stream), but the eight decoded
// patterns are assembled and stored as one 512-bit vector.
NFX_AVX512
void decode_group28_avx(const uint8_t* group, uint32_t exp_base, const int32_t* escapes,
                        float* out) {
  // Meta plane: 40 bits.  Reverse the whole plane once, then each 5-bit field
  // is a plain shift/mask at 35 - 5*i.
  const uint64_t mrev = reverse64_fast(load_u64_fast(group) & ((1ull << 40) - 1ull)) >> 24;
  uint32_t meta[NFX_GROUP];
  bool escaped = true;
  for (int i = 0; i < NFX_GROUP; ++i) {
    meta[i] = static_cast<uint32_t>((mrev >> (35 - 5 * i)) & 0x1Fu);
    if (meta[i] != 0u) escaped = false;
  }
  if (escaped) {
    const __m512i row = _mm512_maskz_loadu_epi32(
        0xFF, escapes + static_cast<size_t>(escape_index(group)) * NFX_GROUP);
    _mm512_mask_storeu_epi32(out, 0xFF, row);
    return;
  }

  // Mantissa plane: 184 bits padded to 192.  Reverse each 64-bit word and
  // store them in reverse order; field i then lives at 169 - 23*i.
  const uint8_t* p = group + kMetaBytes;
  const uint64_t w0 = load_u64_fast(p);
  const uint64_t w1 = load_u64_fast(p + 8);
  const uint64_t w2 = load_u64_fast(p + 16) & ((1ull << 56) - 1ull);
  const uint64_t rev[4] = {reverse64_fast(w2), reverse64_fast(w1), reverse64_fast(w0), 0};
  const uint8_t* rev_bytes = reinterpret_cast<const uint8_t*>(rev);

  uint32_t bits[NFX_GROUP];
  for (int i = 0; i < NFX_GROUP; ++i) {
    const uint32_t off = 169 - 23 * i;
    const uint64_t word = load_u64_fast(rev_bytes + (off >> 3));
    const uint32_t mant = static_cast<uint32_t>((word >> (off & 7)) & 0x7FFFFFu);
    const uint32_t sign = meta[i] >> NFX_DELTA_BITS;
    const uint32_t offset = meta[i] & ((1u << NFX_DELTA_BITS) - 1u);
    const uint32_t exponent = 2u * exp_base + offset;
    bits[i] = (sign << (NF28_TOTAL_BITS - 1)) | (exponent << NF28_MANTISSA_BITS) | mant;
  }
  _mm512_mask_storeu_epi32(out, 0xFF, _mm512_maskz_loadu_epi32(0xFF, bits));
}

NFX_AVX512
void decode_group57_avx(const uint8_t* group, uint32_t exp_base, const int64_t* escapes,
                        int64_t* out) {
  const uint64_t mrev = reverse64_fast(load_u64_fast(group) & ((1ull << 40) - 1ull)) >> 24;
  uint32_t meta[NFX_GROUP];
  bool escaped = true;
  for (int i = 0; i < NFX_GROUP; ++i) {
    meta[i] = static_cast<uint32_t>((mrev >> (35 - 5 * i)) & 0x1Fu);
    if (meta[i] != 0u) escaped = false;
  }
  if (escaped) {
    const __m512i row = _mm512_loadu_si512(
        escapes + static_cast<size_t>(escape_index(group)) * NFX_GROUP);
    _mm512_storeu_si512(out, row);
    return;
  }

  // Mantissa plane: 416 bits padded to 448.  Reverse each 64-bit word and
  // store them in reverse order; field i then lives at 396 - 52*i.
  const uint8_t* p = group + kMetaBytes;
  uint64_t w[7];
  for (int k = 0; k < 7; ++k) w[k] = load_u64_fast(p + 8 * k);
  w[6] &= ((1ull << 32) - 1ull);
  uint64_t rev[8];
  for (int k = 0; k < 7; ++k) rev[k] = reverse64_fast(w[6 - k]);
  rev[7] = 0;
  const uint8_t* rev_bytes = reinterpret_cast<const uint8_t*>(rev);

  uint64_t bits[NFX_GROUP];
  for (int i = 0; i < NFX_GROUP; ++i) {
    const uint32_t off = 396 - 52 * i;
    const uint64_t word = load_u64_fast(rev_bytes + (off >> 3));
    const uint64_t mant = (word >> (off & 7)) & ((1ull << 52) - 1ull);
    const uint64_t sign = meta[i] >> NFX_DELTA_BITS;
    const uint64_t offset = meta[i] & ((1u << NFX_DELTA_BITS) - 1u);
    const uint64_t exponent = 2ull * exp_base + offset;
    bits[i] = (sign << (NF57_TOTAL_BITS - 1)) | (exponent << NF57_MANTISSA_BITS) | mant;
  }
  _mm512_storeu_si512(out, _mm512_loadu_si512(bits));
}

// Padded variants for the final group in a tensor, where the fast path's
// one-word over-read would leave the allocation.
NFX_AVX512
void decode_group28_avx_padded(const uint8_t* group, uint32_t exp_base, const int32_t* escapes,
                               float* out) {
  uint8_t buf[64] = {0};
  for (int i = 0; i < NF28_GROUP_BYTES; ++i) buf[i] = group[i];
  decode_group28_avx(buf, exp_base, escapes, out);
}

NFX_AVX512
void decode_group57_avx_padded(const uint8_t* group, uint32_t exp_base, const int64_t* escapes,
                               int64_t* out) {
  uint8_t buf[128] = {0};
  for (int i = 0; i < NF57_GROUP_BYTES; ++i) buf[i] = group[i];
  decode_group57_avx(buf, exp_base, escapes, out);
}

#endif

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

}  // namespace

// ---------------------------------------------------------------------------
static void check_weight(const torch::Tensor& packed, const torch::Tensor& escapes,
                         int64_t n, int64_t k, int64_t base, bool fp64, bool check_indices = true) {
  const int64_t stride = fp64 ? NF57_GROUP_BYTES : NF28_GROUP_BYTES;
  TORCH_CHECK(packed.device().is_cpu() && packed.scalar_type() == torch::kUInt8 &&
              packed.is_contiguous() && packed.dim() == 2, "expected contiguous CPU uint8 packed matrix");
  TORCH_CHECK(escapes.device().is_cpu() && escapes.scalar_type() == (fp64 ? torch::kInt64 : torch::kInt32) &&
              escapes.is_contiguous() && escapes.dim() == 2 && escapes.size(1) == NFX_GROUP,
              "expected contiguous CPU escape matrix with eight integer bit patterns per row");
  TORCH_CHECK(k > 0 && k % NFX_GROUP == 0 && n == packed.size(0) &&
              packed.size(1) % stride == 0 && packed.size(1) / stride == k / NFX_GROUP,
              "packed shape does not match N/K");
  TORCH_CHECK(base >= 0 && base <= (fp64 ? NF57_MAX_EXP_BASE : NF28_MAX_EXP_BASE),
              "exponent base out of range");
  if (!check_indices) return;  // The checked VBMI decoder validates each escape before its load.
  const auto* bytes = packed.data_ptr<uint8_t>();
  const int64_t groups = packed.numel() / stride;
  const int64_t escape_rows = escapes.size(0);
  int invalid = 0;
#pragma omp parallel for schedule(static) reduction(|:invalid) if(groups > 8192)
  for (int64_t i = 0; i < groups; ++i) {
    const auto* group = bytes + i * stride;
    invalid |= !(load_le64_impl(group) & ((1ull << 40) - 1)) && escape_index(group) >= escape_rows;
  }
  TORCH_CHECK(!invalid, "escape index out of bounds");
}


template <class Out, class Esc>
void unpack_for_range_recovery(const uint8_t* group, uint32_t base, const Esc* escapes, Out* values) {
  if constexpr (std::is_same_v<Out, float>) {
    decode_group28_scalar(group, base, escapes, values);
  } else {
    int64_t bits[NFX_GROUP];
    decode_group57_scalar(group, base, escapes, bits);
    for (int lane = 0; lane < NFX_GROUP; ++lane)
      values[lane] = bits_to_double(static_cast<uint64_t>(bits[lane]));
  }
}

template <class Out, class Esc>
void recover_nonfinite_cpu_output(const torch::Tensor& x, const torch::Tensor& packed,
                                  const torch::Tensor& escapes, uint32_t base,
                                  const Out* bias, torch::Tensor& out, bool indices_checked) {
  auto* output = out.data_ptr<Out>();
  const int64_t n = out.size(1), k = x.size(1);
  if (std::all_of(output, output + out.numel(), [](Out v) { return std::isfinite(v); }))
    return;

  constexpr bool fp64 = std::is_same_v<Out, double>;
  constexpr int stride = fp64 ? NF57_GROUP_BYTES : NF28_GROUP_BYTES;
  const int64_t groups = k / NFX_GROUP;
  // Packed VBMI execution checks escapes itself. Validate before reusing
  // the scalar decoder in the recovery path.
  if (!indices_checked) check_weight(packed, escapes, n, k, base, fp64);
  const auto* input = x.data_ptr<Out>();
  const auto* bytes = packed.data_ptr<uint8_t>();
  const auto* escape_bits = escapes.data_ptr<Esc>();
  for (int64_t index = 0; index < out.numel(); ++index) {
    if (std::isfinite(output[index])) continue;
    const int64_t row = index / n, col = index % n;
    const Out offset = bias != nullptr ? bias[col] : Out{0};
    if (!std::isfinite(offset)) continue;
    int exponent = offset == 0 ? 0 : std::ilogb(offset) + 1;
    const uint8_t* weight_row = bytes + col * groups * stride;
    const Out* input_row = input + row * k;
    bool finite_operands = true;
    for (int64_t group = 0; group < groups && finite_operands; ++group) {
      Out values[NFX_GROUP];
      unpack_for_range_recovery(weight_row + group * stride, base, escape_bits, values);
      for (int lane = 0; lane < NFX_GROUP; ++lane) {
        const Out activation = input_row[group * NFX_GROUP + lane];
        const Out weight = values[lane];
        if (!std::isfinite(activation) || !std::isfinite(weight)) {
          finite_operands = false;
          break;
        }
        if (activation != 0 && weight != 0)
          exponent = std::max(exponent, std::ilogb(activation) + std::ilogb(weight) + 2);
      }
    }
    if (!finite_operands) continue;

    // Align the products before they can overflow either projection dtype.
    // The normalization keeps the reduction in range even where long double
    // has the same exponent range as double.
    long double sum = 0;
    for (int64_t group = 0; group < groups; ++group) {
      Out values[NFX_GROUP];
      unpack_for_range_recovery(weight_row + group * stride, base, escape_bits, values);
      for (int lane = 0; lane < NFX_GROUP; ++lane) {
        const Out activation = input_row[group * NFX_GROUP + lane];
        const Out weight = values[lane];
        if (activation == 0 || weight == 0) continue;
        int x_exponent, w_exponent;
        const long double x_mantissa = std::frexp(static_cast<long double>(activation), &x_exponent);
        const long double w_mantissa = std::frexp(static_cast<long double>(weight), &w_exponent);
        sum += std::scalbn(x_mantissa * w_mantissa, x_exponent + w_exponent - exponent);
      }
    }
    sum += std::scalbn(static_cast<long double>(offset), -exponent);
    output[index] = static_cast<Out>(std::scalbn(sum, exponent));
  }
}

torch::Tensor nfx_cpu_decode28(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                               int64_t n, int64_t k, bool force_scalar) {
  const bool vbmi = !force_scalar && cpu_has_vbmi();
  check_weight(packed, escapes, n, k, exp_base, false, !vbmi);
  auto out = torch::empty({n, k}, packed.options().dtype(torch::kFloat32));
  const int64_t groups = n * (k / NFX_GROUP);
  if (groups == 0) return out;
  auto* dst = out.data_ptr<float>();
  const auto* src = packed.data_ptr<uint8_t>();
  const auto* esc = escapes.data_ptr<int32_t>();
  const uint32_t base = static_cast<uint32_t>(exp_base);
  if ((!force_scalar && cpu_has_avx512())) {
#if NFX_X86
    if (vbmi) {
      decode_vbmi(src, base, esc, dst, groups, escapes.size(0));
      return out;
    }
    const bool parallel = groups >= 8192;
#pragma omp parallel for schedule(static) if (parallel)
    for (int64_t g = 0; g < groups; ++g) {
      const uint8_t* gptr = src + g * NF28_GROUP_BYTES;
      float* optr = dst + g * NFX_GROUP;
      if (g + 1 == groups) {
        decode_group28_avx_padded(gptr, base, esc, optr);
      } else {
        decode_group28_avx(gptr, base, esc, optr);
      }
    }
    return out;
#endif
  }
  const bool parallel = groups >= 8192;
#pragma omp parallel for schedule(static) if (parallel)
  for (int64_t g = 0; g < groups; ++g) {
    decode_group28_scalar(src + g * NF28_GROUP_BYTES, base, esc, dst + g * NFX_GROUP);
  }
  return out;
}

torch::Tensor nfx_cpu_decode57_bits(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
                                    int64_t n, int64_t k, bool force_scalar) {
  const bool vbmi = !force_scalar && cpu_has_vbmi();
  check_weight(packed, escapes, n, k, exp_base, true, !vbmi);
  auto out = torch::empty({n, k}, packed.options().dtype(torch::kInt64));
  const int64_t groups = n * (k / NFX_GROUP);
  if (groups == 0) return out;
  auto* dst = out.data_ptr<int64_t>();
  const auto* src = packed.data_ptr<uint8_t>();
  const auto* esc = escapes.data_ptr<int64_t>();
  const uint32_t base = static_cast<uint32_t>(exp_base);
  if ((!force_scalar && cpu_has_avx512())) {
#if NFX_X86
    if (vbmi) {
      decode_vbmi(src, base, esc, dst, groups, escapes.size(0));
      return out;
    }
    const bool parallel = groups >= 8192;
#pragma omp parallel for schedule(static) if (parallel)
    for (int64_t g = 0; g < groups; ++g) {
      const uint8_t* gptr = src + g * NF57_GROUP_BYTES;
      int64_t* optr = dst + g * NFX_GROUP;
      if (g + 1 == groups) {
        decode_group57_avx_padded(gptr, base, esc, optr);
      } else {
        decode_group57_avx(gptr, base, esc, optr);
      }
    }
    return out;
#endif
  }
  const bool parallel = groups >= 8192;
#pragma omp parallel for schedule(static) if (parallel)
  for (int64_t g = 0; g < groups; ++g) {
    decode_group57_scalar(src + g * NF57_GROUP_BYTES, base, esc, dst + g * NFX_GROUP);
  }
  return out;
}

namespace {

template <int MT>
void linear28_scalar(const float* x, const uint8_t* packed, const int32_t* escapes,
                     uint32_t exp_base, const float* bias, int64_t m_rows, int64_t n_cols,
                     int64_t k, float* out) {
  const int64_t groups_per_row = k / NFX_GROUP;
  const int64_t tiles = ceil_div(m_rows, MT);
#pragma omp parallel for schedule(static)
  for (int64_t wi = 0; wi < tiles * n_cols; ++wi) {
    const int64_t n = wi % n_cols;
    const int64_t m0 = (wi / n_cols) * MT;
    float acc[MT];
    for (int j = 0; j < MT; ++j) acc[j] = 0.0f;
    const uint8_t* wrow = packed + n * groups_per_row * NF28_GROUP_BYTES;
    for (int64_t g = 0; g < groups_per_row; ++g) {
      float wbuf[NFX_GROUP];
      decode_group28_scalar(wrow + g * NF28_GROUP_BYTES, exp_base, escapes, wbuf);
      const int64_t col = g * NFX_GROUP;
      for (int j = 0; j < MT; ++j) {
        const int64_t m = m0 + j;
        if (m >= m_rows) break;
        const float* xr = x + m * k + col;
        for (int i = 0; i < NFX_GROUP; ++i) {
          acc[j] = std::fma(xr[i], wbuf[i], acc[j]);
        }
      }
    }
    for (int j = 0; j < MT; ++j) {
      const int64_t m = m0 + j;
      if (m < m_rows) out[m * n_cols + n] = acc[j] + bias_at(bias, n);
    }
  }
}

template <int MT>
void linear57_scalar(const double* x, const uint8_t* packed, const int64_t* escapes,
                     uint32_t exp_base, const double* bias, int64_t m_rows, int64_t n_cols,
                     int64_t k, double* out) {
  const int64_t groups_per_row = k / NFX_GROUP;
  const int64_t tiles = ceil_div(m_rows, MT);
#pragma omp parallel for schedule(static)
  for (int64_t wi = 0; wi < tiles * n_cols; ++wi) {
    const int64_t n = wi % n_cols;
    const int64_t m0 = (wi / n_cols) * MT;
    double acc[MT];
    for (int j = 0; j < MT; ++j) acc[j] = 0.0;
    const uint8_t* wrow = packed + n * groups_per_row * NF57_GROUP_BYTES;
    for (int64_t g = 0; g < groups_per_row; ++g) {
      int64_t wbits[NFX_GROUP];
      decode_group57_scalar(wrow + g * NF57_GROUP_BYTES, exp_base, escapes, wbits);
      const int64_t col = g * NFX_GROUP;
      for (int j = 0; j < MT; ++j) {
        const int64_t m = m0 + j;
        if (m >= m_rows) break;
        const double* xr = x + m * k + col;
        for (int i = 0; i < NFX_GROUP; ++i) {
          acc[j] = std::fma(xr[i], bits_to_double(static_cast<uint64_t>(wbits[i])), acc[j]);
        }
      }
    }
    for (int j = 0; j < MT; ++j) {
      const int64_t m = m0 + j;
      if (m < m_rows) out[m * n_cols + n] = acc[j] + bias_at(bias, n);
    }
  }
}

#if NFX_X86
template <int MT>
NFX_AVX512
void linear28_avx(const float* x, const uint8_t* packed, const int32_t* escapes,
                  uint32_t exp_base, const float* bias, int64_t m_rows, int64_t n_cols,
                  int64_t k, float* out) {
  const int64_t groups_per_row = k / NFX_GROUP;
  const int64_t tiles = ceil_div(m_rows, MT);
#pragma omp parallel for schedule(static)
  for (int64_t wi = 0; wi < tiles * n_cols; ++wi) {
    const int64_t n = wi % n_cols;
    const int64_t m0 = (wi / n_cols) * MT;
    __m512 acc[MT];
    for (int j = 0; j < MT; ++j) acc[j] = _mm512_setzero_ps();
    const uint8_t* wrow = packed + n * groups_per_row * NF28_GROUP_BYTES;
    for (int64_t g = 0; g < groups_per_row; ++g) {
      float wbuf[NFX_GROUP];
      const uint8_t* gptr = wrow + g * NF28_GROUP_BYTES;
      if (n + 1 == n_cols && g + 1 == groups_per_row) {
        decode_group28_avx_padded(gptr, exp_base, escapes, wbuf);
      } else {
        decode_group28_avx(gptr, exp_base, escapes, wbuf);
      }
      const __m512 wv = _mm512_maskz_loadu_ps(0xFF, wbuf);
      const int64_t col = g * NFX_GROUP;
      for (int j = 0; j < MT; ++j) {
        const int64_t m = m0 + j;
        if (m >= m_rows) break;
        const __m512 xv = _mm512_maskz_loadu_ps(0xFF, x + m * k + col);
        acc[j] = _mm512_mask3_fmadd_ps(xv, wv, acc[j], 0xFF);
      }
    }
    for (int j = 0; j < MT; ++j) {
      const int64_t m = m0 + j;
      if (m < m_rows) out[m * n_cols + n] = _mm512_reduce_add_ps(acc[j]) + bias_at(bias, n);
    }
  }
}

template <int MT>
NFX_AVX512
void linear57_avx(const double* x, const uint8_t* packed, const int64_t* escapes,
                  uint32_t exp_base, const double* bias, int64_t m_rows, int64_t n_cols,
                  int64_t k, double* out) {
  const int64_t groups_per_row = k / NFX_GROUP;
  const int64_t tiles = ceil_div(m_rows, MT);
#pragma omp parallel for schedule(static)
  for (int64_t wi = 0; wi < tiles * n_cols; ++wi) {
    const int64_t n = wi % n_cols;
    const int64_t m0 = (wi / n_cols) * MT;
    __m512d acc[MT];
    for (int j = 0; j < MT; ++j) acc[j] = _mm512_setzero_pd();
    const uint8_t* wrow = packed + n * groups_per_row * NF57_GROUP_BYTES;
    for (int64_t g = 0; g < groups_per_row; ++g) {
      int64_t wbits[NFX_GROUP];
      const uint8_t* gptr = wrow + g * NF57_GROUP_BYTES;
      if (n + 1 == n_cols && g + 1 == groups_per_row) {
        decode_group57_avx_padded(gptr, exp_base, escapes, wbits);
      } else {
        decode_group57_avx(gptr, exp_base, escapes, wbits);
      }
      const __m512d wv = _mm512_castsi512_pd(_mm512_loadu_si512(wbits));
      const int64_t col = g * NFX_GROUP;
      for (int j = 0; j < MT; ++j) {
        const int64_t m = m0 + j;
        if (m >= m_rows) break;
        const __m512d xv = _mm512_loadu_pd(x + m * k + col);
        acc[j] = _mm512_fmadd_pd(xv, wv, acc[j]);
      }
    }
    for (int j = 0; j < MT; ++j) {
      const int64_t m = m0 + j;
      if (m < m_rows) out[m * n_cols + n] = _mm512_reduce_add_pd(acc[j]) + bias_at(bias, n);
    }
  }
}
#endif

template <int MT>
void run_linear28(bool avx, const float* x, const uint8_t* packed, const int32_t* escapes,
                  uint32_t exp_base, const float* bias, int64_t m_rows, int64_t n_cols,
                  int64_t k, float* out) {
#if NFX_X86
  if (avx) {
    linear28_avx<MT>(x, packed, escapes, exp_base, bias, m_rows, n_cols, k, out);
    return;
  }
#endif
  (void)avx;
  linear28_scalar<MT>(x, packed, escapes, exp_base, bias, m_rows, n_cols, k, out);
}

template <int MT>
void run_linear57(bool avx, const double* x, const uint8_t* packed, const int64_t* escapes,
                  uint32_t exp_base, const double* bias, int64_t m_rows, int64_t n_cols,
                  int64_t k, double* out) {
#if NFX_X86
  if (avx) {
    linear57_avx<MT>(x, packed, escapes, exp_base, bias, m_rows, n_cols, k, out);
    return;
  }
#endif
  (void)avx;
  linear57_scalar<MT>(x, packed, escapes, exp_base, bias, m_rows, n_cols, k, out);
}

}  // namespace

torch::Tensor nfx_cpu_linear28(torch::Tensor x, torch::Tensor packed, torch::Tensor escapes,
                               int64_t exp_base, std::optional<torch::Tensor> bias, int64_t mtile, bool force_scalar, bool prefill) {
  TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == torch::kFloat32 && x.is_contiguous() &&
              x.dim() == 2, "expected contiguous CPU activation matrix of projection dtype");
  TORCH_CHECK(packed.dim() == 2, "expected packed matrix");
  const int64_t m_rows = x.size(0), k = x.size(1), n_cols = packed.size(0);
  TORCH_CHECK(!bias || (bias->device().is_cpu() && bias->scalar_type() == x.scalar_type() &&
              bias->is_contiguous() && bias->dim() == 1 && bias->size(0) == n_cols), "invalid CPU bias vector");
  const bool vbmi = !force_scalar && (m_rows == 1 || (prefill && m_rows > 0)) && cpu_has_vbmi();
  check_weight(packed, escapes, n_cols, k, exp_base, false, !vbmi);
  auto out = torch::empty({m_rows, n_cols}, x.options());
  if (m_rows == 0 || n_cols == 0) return out;
  const auto* esc = escapes.data_ptr<int32_t>();
  const uint32_t base = static_cast<uint32_t>(exp_base);
  const float* xp = x.data_ptr<float>();
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const float* bp = bias ? bias->data_ptr<float>() : nullptr;
  const auto finish = [&]() {
    recover_nonfinite_cpu_output<float, int32_t>(x, packed, escapes, base, bp, out, !vbmi);
    return out;
  };
  float* op = out.data_ptr<float>();
  const bool avx = (!force_scalar && cpu_has_avx512());
#if NFX_X86
  if (vbmi && prefill && m_rows > 1) {
    prefill_vbmi<int32_t, float>(x, packed, escapes, base, bp, out);
    return finish();
  }
  if (vbmi) {
    gemv_vbmi(xp, wp, esc, base, bp, n_cols, k, op, escapes.size(0));
    return finish();
  }
#endif
  const int mt = static_cast<int>(std::clamp<int64_t>(mtile, 1, 32));
  switch (mt) {
    case 1: run_linear28<1>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    case 2: run_linear28<2>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    case 4: run_linear28<4>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    case 16: run_linear28<16>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    case 32: run_linear28<32>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    default: run_linear28<8>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
  }
  return finish();
}

torch::Tensor nfx_cpu_linear57(torch::Tensor x, torch::Tensor packed, torch::Tensor escapes,
                               int64_t exp_base, std::optional<torch::Tensor> bias, int64_t mtile, bool force_scalar, bool prefill) {
  TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == torch::kFloat64 && x.is_contiguous() &&
              x.dim() == 2, "expected contiguous CPU activation matrix of projection dtype");
  TORCH_CHECK(packed.dim() == 2, "expected packed matrix");
  const int64_t m_rows = x.size(0), k = x.size(1), n_cols = packed.size(0);
  TORCH_CHECK(!bias || (bias->device().is_cpu() && bias->scalar_type() == x.scalar_type() &&
              bias->is_contiguous() && bias->dim() == 1 && bias->size(0) == n_cols), "invalid CPU bias vector");
  const bool vbmi = !force_scalar && (m_rows == 1 || (prefill && m_rows > 0)) && cpu_has_vbmi();
  check_weight(packed, escapes, n_cols, k, exp_base, true, !vbmi);
  auto out = torch::empty({m_rows, n_cols}, x.options());
  if (m_rows == 0 || n_cols == 0) return out;
  const auto* esc = escapes.data_ptr<int64_t>();
  const uint32_t base = static_cast<uint32_t>(exp_base);
  const double* xp = x.data_ptr<double>();
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const double* bp = bias ? bias->data_ptr<double>() : nullptr;
  const auto finish = [&]() {
    recover_nonfinite_cpu_output<double, int64_t>(x, packed, escapes, base, bp, out, !vbmi);
    return out;
  };
  double* op = out.data_ptr<double>();
  const bool avx = (!force_scalar && cpu_has_avx512());
#if NFX_X86
  if (vbmi && prefill && m_rows > 1) {
    prefill_vbmi<int64_t, double>(x, packed, escapes, base, bp, out);
    return finish();
  }
  if (vbmi) {
    gemv_vbmi(xp, wp, esc, base, bp, n_cols, k, op, escapes.size(0));
    return finish();
  }
#endif
  const int mt = static_cast<int>(std::clamp<int64_t>(mtile, 1, 32));
  switch (mt) {
    case 1: run_linear57<1>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    case 2: run_linear57<2>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    case 4: run_linear57<4>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    case 16: run_linear57<16>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    case 32: run_linear57<32>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
    default: run_linear57<8>(avx, xp, wp, esc, base, bp, m_rows, n_cols, k, op); break;
  }
  return finish();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("has_vbmi", &cpu_has_vbmi);
  m.def("decode28", &nfx_cpu_decode28, "Decode NF28 to float32",
        pybind11::arg("packed"), pybind11::arg("escapes"), pybind11::arg("exp_base"), pybind11::arg("n"), pybind11::arg("k"), pybind11::arg("force_scalar") = false);
  m.def("decode57_bits", &nfx_cpu_decode57_bits, "Decode NF57 to int64 bit patterns",
        pybind11::arg("packed"), pybind11::arg("escapes"), pybind11::arg("exp_base"), pybind11::arg("n"), pybind11::arg("k"), pybind11::arg("force_scalar") = false);
  m.def("linear28", &nfx_cpu_linear28, "NF28 tiled linear (float32)",
        pybind11::arg("x"), pybind11::arg("packed"), pybind11::arg("escapes"), pybind11::arg("exp_base"), pybind11::arg("bias"), pybind11::arg("mtile"), pybind11::arg("force_scalar") = false, pybind11::arg("prefill") = false);
  m.def("linear57", &nfx_cpu_linear57, "NF57 tiled linear (float64)",
        pybind11::arg("x"), pybind11::arg("packed"), pybind11::arg("escapes"), pybind11::arg("exp_base"), pybind11::arg("bias"), pybind11::arg("mtile"), pybind11::arg("force_scalar") = false, pybind11::arg("prefill") = false);
}
