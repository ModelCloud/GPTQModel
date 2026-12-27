# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Word-wise Metal decoding of an NF28 group, shared by the fused kernels.

NF28 stores eight FP32 values in 28 bytes: a 40-bit meta plane (eight 5-bit
``sign << 4 | exponent_delta`` fields) followed by a 184-bit mantissa plane
(eight 23-bit fields). Fields are written most-significant-bit first into a
little-endian bit stream, so a field is
``reverse_bits((stream >> offset) & mask)``.

The scalar reference reads the stream one bit at a time -- 28 byte probes per
value. This header loads the group as seven aligned ``uint32`` words (28 is a
multiple of four, so every group is 4-byte aligned) and extracts each field
with two shifts and one ``reverse_bits``, which maps to a single ``rbit``.

Both forms are bit exact; ``tests/test_nfx_metal_decode.py`` asserts that on
random groups, including the escaped ones.
"""

from __future__ import annotations


#: Metal declarations appended to a fused kernel's header.
NF28_GROUP_HEADER = r"""
// Reverse the low `width` bits of `raw` into the low `width` positions.
inline uint nfx_rev(uint raw, uint width) {
  return reverse_bits(raw) >> (32u - width);
}

// Extract `width` bits at bit-stream offset `off` from seven little-endian
// words. `off + width` may reach 224, so the window spans two words.
inline uint nfx_word_field(const thread uint* wv, uint off, uint width) {
  uint i = off >> 5;
  uint sh = off & 31u;
  ulong lo = (ulong)wv[i];
  ulong hi = (i + 1u < 7u) ? (ulong)wv[i + 1u] : 0ul;
  uint raw = (uint)(((lo | (hi << 32)) >> sh) & ((1ul << width) - 1ul));
  return nfx_rev(raw, width);
}

// Decode one 28-byte NF28 group into `out[0..7]`.
// Returns false for an escaped group, whose eight raw FP32 patterns live in
// the escape table indexed by the little-endian bytes 5..8 of the group; the
// caller performs that lookup.
inline bool nfx28_words(device const uchar* g, uint exp_base, thread float* out) {
  device const uint* w = (device const uint*)g;
  uint wv[7];
  for (uint i = 0; i < 7u; ++i) wv[i] = w[i];
  ulong meta64 = (ulong)wv[0] | ((ulong)wv[1] << 32);
  if ((meta64 & 0xFFFFFFFFFFul) == 0ul) return false;
  for (uint i = 0; i < 8u; ++i) {
    uint meta = nfx_rev((uint)((meta64 >> (i * 5u)) & 31ul), 5u);
    uint mant = nfx_word_field(wv, 40u + i * 23u, 23u);
    uint exp = 2u * exp_base + (meta & 15u);
    out[i] = as_type<float>(((meta >> 4) << 31) | (exp << 23) | mant);
  }
  return true;
}

// Little-endian 32-bit escape index stored at bytes 5..8 of an escaped group.
inline uint nfx28_escape_index(device const uchar* g) {
  return (uint)g[5] | ((uint)g[6] << 8) | ((uint)g[7] << 16) | ((uint)g[8] << 24);
}
"""


__all__ = ["NF28_GROUP_HEADER"]
