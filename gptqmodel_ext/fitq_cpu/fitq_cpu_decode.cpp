// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// FITQ trellis decoder for CPUs (torch.ops.gptqmodel_fitq_cpu.dequant_rows).
//
// Same decode rules as gptqmodel_ext/fitq/fitq_kernels.cu (dequant_kernel) and
// `decode_rings` / `ring_values` in gptqmodel/quantization/fitq_codec.py:
// FORMAT.md v1.0 §6 (https://github.com/Morrowmake/fitq, Copyright 2026
// Morrowmake, CC BY 4.0). Only a bounded row range is decoded per call, so the
// caller never retains a dense weight matrix.

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <cmath>
#include <cstdint>

namespace fitq_cpu {
namespace {

constexpr uint32_t kSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
constexpr int kTile = 16;
constexpr int kSteps = 64;  // four-value steps per 256-value tile

struct Code {
  int L;
  int kS;    // trellis bits per step (kS_c for split codes)
  int W;     // words per tile
  int Wc;    // trellis words per tile (== W for the monolithic family)
  int f_bits;
  int sc;
  int delta;
  int family;  // 0 SyAv, 1 split Q2, 2 split Q3
};

// L-bit tail-biting window ending before trellis bit `e` of a `words`-word
// ring (MSB-first). Mirrors the CUDA helper of the same name.
inline uint32_t window(const uint32_t* w, int words, int e, int L) {
  const int bits = words * 32;
  int s = e - L;
  if (s < 0) s += bits;
  const int i = s >> 5;
  const int j = (i + 1 == words) ? 0 : i + 1;
  const uint64_t pair = (static_cast<uint64_t>(w[i]) << 32) | w[j];
  const uint32_t top = static_cast<uint32_t>((pair << (s & 31)) >> 32);
  return L == 32 ? top : (top >> (32 - L));
}

inline uint32_t fine_word(const uint32_t* wf, int t, int f_bits) {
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

// Value word of step `t` of one tile: four q bytes, byte 0 first.
inline uint32_t step_word(const uint32_t* w, int t, const Code& c) {
  const uint32_t x = window(w, c.Wc, (t + 1) * c.kS, c.L);
  if (c.family == 0) {
    const uint32_t r1 = x * kSyAv[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
  }
  const uint32_t a = x * kK0[t & 3];
  uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  if (c.family == 2) cv += (x * kK1[t & 3]) & 0x0F0F0F0Fu;
  return static_cast<uint32_t>(c.sc) * cv + static_cast<uint32_t>(c.delta) * fine_word(w + c.Wc, t, c.f_bits);
}

inline Code make_code(int family, int64_t L, int64_t kS, int64_t f_bits, int64_t sc, int64_t delta) {
  Code c;
  c.family = family;
  c.L = static_cast<int>(L);
  c.kS = static_cast<int>(kS);
  c.f_bits = static_cast<int>(f_bits);
  c.sc = static_cast<int>(sc);
  c.delta = static_cast<int>(delta);
  const int step_bits = c.kS + 4 * c.f_bits;
  c.W = (kSteps * step_bits + 31) / 32;
  c.Wc = (kSteps * c.kS + 31) / 32;
  return c;
}

}  // namespace

// Decode `streams[row_start/16 : row_end/16]` into the rotated-basis weight
// `W~[row_start:row_end]` (fp32). `row_start` and `row_end` are multiples of
// 16; the stream slice starts on a tile-row boundary.
at::Tensor dequant_rows(const at::Tensor& streams, const at::Tensor& s_row, int64_t L, int64_t kS, int64_t family,
                        int64_t sc, int64_t delta, int64_t f_bits, double centre, double unit, int64_t rows,
                        int64_t cols, int64_t row_start, int64_t row_end) {
  TORCH_CHECK(streams.device().is_cpu(), "FITQ CPU decode: streams must be a CPU tensor");
  TORCH_CHECK(s_row.device().is_cpu(), "FITQ CPU decode: s_row must be a CPU tensor");
  TORCH_CHECK(streams.scalar_type() == at::kInt, "FITQ CPU decode: streams must be int32");
  TORCH_CHECK(s_row.scalar_type() == at::kHalf, "FITQ CPU decode: s_row must be float16");
  TORCH_CHECK(streams.is_contiguous(), "FITQ CPU decode: streams must be contiguous");
  TORCH_CHECK(s_row.is_contiguous(), "FITQ CPU decode: s_row must be contiguous");
  TORCH_CHECK(family >= 0 && family <= 2, "FITQ CPU decode: family must be 0, 1 or 2");
  TORCH_CHECK(L >= 1 && L <= 32, "FITQ CPU decode: L must be in [1, 32]");
  TORCH_CHECK(kS >= 1 && kS <= 32, "FITQ CPU decode: kS must be in [1, 32]");
  TORCH_CHECK(f_bits == 0 || f_bits == 2 || f_bits == 3 || f_bits == 4,
              "FITQ CPU decode: f_bits must be 0, 2, 3 or 4");
  TORCH_CHECK(sc >= 0 && delta >= 0, "FITQ CPU decode: sc and delta must be non-negative");
  TORCH_CHECK(std::isfinite(centre) && std::isfinite(unit), "FITQ CPU decode: centre and unit must be finite");
  TORCH_CHECK(rows % kTile == 0 && cols % kTile == 0, "FITQ CPU decode: rows and cols must be multiples of 16");
  TORCH_CHECK(row_start >= 0 && row_start < row_end && row_end <= rows,
              "FITQ CPU decode: invalid row range [", row_start, ", ", row_end, ") for ", rows, " rows");
  TORCH_CHECK(row_start % kTile == 0 && row_end % kTile == 0,
              "FITQ CPU decode: row range must align to the 16-row tile");
  TORCH_CHECK(s_row.numel() == rows, "FITQ CPU decode: s_row size mismatch");
  TORCH_CHECK(streams.dim() == 2, "FITQ CPU decode: streams must be 2-D");

  const Code c = make_code(static_cast<int>(family), L, kS, f_bits, sc, delta);
  const int64_t tiles_k = cols / kTile;
  const int64_t n_tiles = (rows / kTile) * tiles_k;
  TORCH_CHECK(streams.size(0) == n_tiles && streams.size(1) == c.W,
              "FITQ CPU decode: stream size mismatch (expected [", n_tiles, ", ", c.W, "], got [",
              streams.size(0), ", ", streams.size(1), "])");

  auto out = at::empty({row_end - row_start, cols}, streams.options().dtype(at::kFloat));

  const auto* stream_ptr = reinterpret_cast<const uint32_t*>(streams.data_ptr<int32_t>());
  const auto* s_ptr = reinterpret_cast<const at::Half*>(s_row.data_ptr<at::Half>());
  auto* out_ptr = out.data_ptr<float>();
  const float centre_f = static_cast<float>(centre);
  const float unit_f = static_cast<float>(unit);
  const int64_t first = (row_start / kTile) * tiles_k;
  const int64_t last = (row_end / kTile) * tiles_k;

  at::parallel_for(first, last, 8, [&](int64_t begin, int64_t end) {
    for (int64_t tile = begin; tile < end; ++tile) {
      const int64_t rel = tile - first;
      const int64_t row0 = row_start + (rel / tiles_k) * kTile;
      const int64_t col0 = (rel % tiles_k) * kTile;
      const uint32_t* w = stream_ptr + static_cast<size_t>(tile) * c.W;
      float* dst0 = out_ptr + static_cast<size_t>(row0 - row_start) * cols + col0;
      const at::Half* sr = s_ptr + row0;
      for (int r = 0; r < kTile; ++r) {
        const float scale = static_cast<float>(sr[r]);
        float* dst = dst0 + static_cast<size_t>(r) * cols;
        for (int g = 0; g < 4; ++g) {
          const uint32_t word = step_word(w, 4 * r + g, c);
          for (int v = 0; v < 4; ++v) {
            const float q = static_cast<float>((word >> (8 * v)) & 255u);
            dst[4 * g + v] = ((q - centre_f) * unit_f) * scale;
          }
        }
      }
    }
  });
  return out;
}

}  // namespace fitq_cpu
