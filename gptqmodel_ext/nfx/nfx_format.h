// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
/*
 * Shared NFX (NF28/NF57) format constants and bit-unpacking helpers.
 *
 * Included by the CUDA, HIP and CPU translation units so every backend decodes
 * the identical byte stream produced by gptqmodel_nfx.core.
 *
 * Group layout, eight values per byte-aligned group:
 *
 *   [ meta plane ][ mantissa plane ]
 *
 *   meta:     1 + delta_bits bits per value, MSB first, where
 *             meta = (sign << delta_bits) | offset and
 *             offset = exponent - 2 * exp_base.
 *   mantissa: mantissa_bits bits per value, MSB first.
 *   escape:   when all eight metas are zero, bytes [meta_bytes, meta_bytes + 4)
 *             hold a little-endian uint32 index into the escape table, whose
 *             rows are the eight raw bit patterns.
 *
 * Bit addressing matches gptqmodel_nfx.core._pack_fixed: bit b of a plane
 * lives in byte (b >> 3) at bit position (b & 7).
 */

#ifndef GPTQMODEL_NFX_FORMAT_H
#define GPTQMODEL_NFX_FORMAT_H

#include <stdint.h>

#define NFX_GROUP 8
#define NFX_DELTA_BITS 4
#define NFX_META_BITS (1 + NFX_DELTA_BITS)
#define NFX_META_BYTES (NFX_GROUP * NFX_META_BITS / 8)

/* NF28: IEEE-754 binary32, 1 + 4 + 23 = 28 bits per value. */
#define NF28_TOTAL_BITS 32
#define NF28_EXP_BITS 8
#define NF28_MANTISSA_BITS 23
#define NF28_GROUP_BYTES 28
#define NF28_MAX_EXP_BASE 120

/* NF57: IEEE-754 binary64, 1 + 4 + 52 = 57 bits per value. */
#define NF57_TOTAL_BITS 64
#define NF57_EXP_BITS 11
#define NF57_MANTISSA_BITS 52
#define NF57_GROUP_BYTES 57
#define NF57_MAX_EXP_BASE 1016

#define NFX_DEVICE __device__ __forceinline__

/* Read ``width`` bits starting at ``bit_off``, MSB first. */
NFX_DEVICE uint32_t nfx_load_bits(const uint8_t* p, uint32_t bit_off, uint32_t width) {
  uint32_t v = 0;
  for (uint32_t k = 0; k < width; ++k) {
    const uint32_t b = bit_off + k;
    const uint32_t bit = (p[b >> 3] >> (b & 7)) & 1u;
    v |= bit << (width - 1 - k);
  }
  return v;
}

/* 64-bit variant for the NF57 mantissa plane. */
NFX_DEVICE uint64_t nfx_load_bits64(const uint8_t* p, uint32_t bit_off, uint32_t width) {
  uint64_t v = 0;
  for (uint32_t k = 0; k < width; ++k) {
    const uint32_t b = bit_off + k;
    const uint64_t bit = (p[b >> 3] >> (b & 7)) & 1u;
    v |= bit << (width - 1 - k);
  }
  return v;
}

/* Little-endian uint32 escape index stored in the mantissa plane. */
NFX_DEVICE uint32_t nfx_escape_index(const uint8_t* g) {
  const uint8_t* p = g + NFX_META_BYTES;
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// Bounds travel with the table so even a corrupt packed group cannot address
// storage outside the tensor. Emit zero bits for an invalid escape row.
template <typename T>
struct NfxEscapes {
  const T* data;
  int64_t rows;

  NFX_DEVICE void decode(const uint8_t* group, T* out) const {
    const uint32_t index = nfx_escape_index(group);
#pragma unroll
    for (int i = 0; i < NFX_GROUP; ++i) {
      out[i] = index < rows ? data[static_cast<uint64_t>(index) * NFX_GROUP + i] : 0;
    }
  }
};

/*
 * Decode one NF28 group to eight float32 bit patterns.
 * ``escapes`` may be null when the caller knows the matrix has no escapes.
 */
NFX_DEVICE void nfx_decode_group28(const uint8_t* g, uint32_t exp_base, const uint32_t* escapes,
                                   uint32_t* out8) {
  uint32_t meta[NFX_GROUP];
  uint32_t mant[NFX_GROUP];
  bool escaped = true;
  for (uint32_t i = 0; i < NFX_GROUP; ++i) {
    meta[i] = nfx_load_bits(g, i * NFX_META_BITS, NFX_META_BITS);
    mant[i] = nfx_load_bits(g + NFX_META_BYTES, i * NF28_MANTISSA_BITS, NF28_MANTISSA_BITS);
    if (meta[i] != 0u) escaped = false;
  }
  if (escaped) {
    const uint32_t idx = nfx_escape_index(g);
    for (uint32_t i = 0; i < NFX_GROUP; ++i) out8[i] = escapes[idx * NFX_GROUP + i];
    return;
  }
  for (uint32_t i = 0; i < NFX_GROUP; ++i) {
    const uint32_t sign = meta[i] >> NFX_DELTA_BITS;
    const uint32_t offset = meta[i] & ((1u << NFX_DELTA_BITS) - 1u);
    const uint32_t exponent = 2u * exp_base + offset;
    out8[i] = (sign << (NF28_TOTAL_BITS - 1)) | (exponent << NF28_MANTISSA_BITS) | mant[i];
  }
}

/* Decode one NF57 group to eight float64 bit patterns. */
NFX_DEVICE void nfx_decode_group57(const uint8_t* g, uint32_t exp_base, NfxEscapes<uint64_t> escapes,
                                   uint64_t* out8) {
  uint64_t meta[NFX_GROUP];
  uint64_t mant[NFX_GROUP];
  bool escaped = true;
  for (uint32_t i = 0; i < NFX_GROUP; ++i) {
    meta[i] = nfx_load_bits64(g, i * NFX_META_BITS, NFX_META_BITS);
    mant[i] = nfx_load_bits64(g + NFX_META_BYTES, i * NF57_MANTISSA_BITS, NF57_MANTISSA_BITS);
    if (meta[i] != 0ull) escaped = false;
  }
  if (escaped) {
    escapes.decode(g, out8);
    return;
  }
  for (uint32_t i = 0; i < NFX_GROUP; ++i) {
    const uint64_t sign = meta[i] >> NFX_DELTA_BITS;
    const uint64_t offset = meta[i] & ((1ull << NFX_DELTA_BITS) - 1ull);
    const uint64_t exponent = 2ull * (uint64_t)exp_base + offset;
    out8[i] = (sign << (NF57_TOTAL_BITS - 1)) | (exponent << NF57_MANTISSA_BITS) | mant[i];
  }
}

/* Double-double add of the exact pair (b, be) into (ah, al). */
NFX_DEVICE void nfx_dd_add(float& ah, float& al, float b, float be) {
  const float s = ah + b;
  const float bb = s - ah;
  const float e = (ah - (s - bb)) + (b - bb);
  const float t = al + (e + be);
  const float r = s + t;
  const float rr = t - (r - s);
  ah = r;
  al = rr;
}

#endif /* GPTQMODEL_NFX_FORMAT_H */
