// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// One CPTC Viterbi step, compiled once per ISA. cptc_cpu_encode.cpp includes
// this header with CPTC_ISA/CPTC_NS/CPTC_TARGET for scalar, AVX2, AVX-512 and
// AArch64 NEON.
// Every path evaluates the same FP32 operations in the same order and keeps
// the lowest branch id on ties, so the selected paths are bit-identical.

namespace CPTC_NS {

template <int Bits>
CPTC_TARGET inline void step(const float* decoded, const float* prev, float* curr, uint8_t* back,
                             float target, int prefixes, int mask, bool use_prev, bool store,
                             int pinned) {
  constexpr int choices = 1 << Bits;
#if CPTC_ISA == 0
  step_scalar<Bits>(decoded, prev, curr, back, target, prefixes, mask, use_prev, store, pinned);
  return;
#elif CPTC_ISA == 3
  // AArch64 NEON: four float32 lanes per vector. The pinned first step of the
  // second pass and any trellis narrower than one vector use the shared scalar
  // reduction. Ties are resolved by taking the lowest equal lane, matching the
  // scalar strict ``<`` comparison.
  if (pinned >= 0) {
    step_scalar<Bits>(decoded, prev, curr, back, target, prefixes, mask, use_prev, store, pinned);
    return;
  }
  constexpr int kVec = 4;
  if constexpr (choices < kVec) {
    step_scalar<Bits>(decoded, prev, curr, back, target, prefixes, mask, use_prev, store, pinned);
    return;
  } else {
    constexpr int nvec = choices / kVec;
    // When the trellis is shallower than the branch group, ``base`` is a
    // multiple of ``prefixes`` so every predecessor index is ``u & mask``,
    // independent of the prefix. Replicate it once so the packed loads stay
    // contiguous instead of wrapping inside each vector.
    const bool replicated = use_prev && prefixes < choices;
    float prev_rep[choices];
    if (replicated) {
      for (int u = 0; u < choices; ++u) {
        prev_rep[u] = prev[u & mask];
      }
    }
    const float* prev_src = replicated ? prev_rep : prev;
    const uint32x4_t lanebits = {1u, 2u, 4u, 8u};
    for (int p = 0; p < prefixes; ++p) {
      const int base = p * choices;
      const int prev_base = replicated ? 0 : (base & mask);
      float32x4_t scores[nvec];
      const float32x4_t tv = vdupq_n_f32(target);
      for (int v = 0; v < nvec; ++v) {
        const int offset = v * kVec;
        const float32x4_t d = vld1q_f32(decoded + base + offset);
        const float32x4_t diff = vsubq_f32(tv, d);
        float32x4_t score = vmulq_f32(diff, diff);
        if (use_prev) {
          score = vaddq_f32(score, vld1q_f32(prev_src + prev_base + offset));
        }
        scores[v] = score;
      }
      float32x4_t reduced = scores[0];
      for (int v = 1; v < nvec; ++v) {
        reduced = vminq_f32(reduced, scores[v]);
      }
      const float best = vminvq_f32(reduced);
      const float32x4_t bv = vdupq_n_f32(best);
      uint64_t eq = 0;
      for (int v = 0; v < nvec; ++v) {
        const uint32x4_t eqv = vceqq_f32(scores[v], bv);
        // An equal lane is all ones, so masking with the lane weights yields
        // the 4-bit equality bitmap directly.
        const uint32x4_t lane = vandq_u32(eqv, lanebits);
        eq |= static_cast<uint64_t>(vaddvq_u32(lane)) << (kVec * v);
      }
      const int selected = eq ? __builtin_ctzll(eq) : 0;
      curr[p] = best;
      if (store) {
        back[p] = static_cast<uint8_t>(selected);
      }
    }
  }
#else
  // The pinned first step of the second pass has at most one qualifying
  // branch per prefix, and a short trellis wraps its predecessor index inside
  // the branch loop. Both use the shared scalar reduction.
  if (pinned >= 0 || prefixes < choices) {
    step_scalar<Bits>(decoded, prev, curr, back, target, prefixes, mask, use_prev, store, pinned);
    return;
  }
  constexpr int kVec = CPTC_ISA == 2 ? 16 : 8;
  if constexpr (choices < kVec) {
    // A trellis narrower than one vector has no packed branch group.
    step_scalar<Bits>(decoded, prev, curr, back, target, prefixes, mask, use_prev, store, pinned);
    return;
  } else {
    constexpr int nvec = choices / kVec;
    for (int p = 0; p < prefixes; ++p) {
      const int base = p * choices;
      const int prev_base = base & mask;
#if CPTC_ISA == 2
      __m512 scores[nvec];
      const __m512 tv = _mm512_set1_ps(target);
      for (int v = 0; v < nvec; ++v) {
        const int offset = v * kVec;
        const __m512 d = _mm512_loadu_ps(decoded + base + offset);
        const __m512 diff = _mm512_sub_ps(tv, d);
        __m512 score = _mm512_mul_ps(diff, diff);
        if (use_prev) {
          score = _mm512_add_ps(score, _mm512_loadu_ps(prev + prev_base + offset));
        }
        scores[v] = score;
      }
      __m512 reduced = scores[0];
      for (int v = 1; v < nvec; ++v) {
        reduced = _mm512_min_ps(reduced, scores[v]);
      }
      const float best = _mm512_reduce_min_ps(reduced);
      const __m512 bv = _mm512_set1_ps(best);
      uint64_t eq = 0;
      for (int v = 0; v < nvec; ++v) {
        eq |= static_cast<uint64_t>(_mm512_cmp_ps_mask(scores[v], bv, _CMP_EQ_OQ)) << (kVec * v);
      }
      const int selected = eq ? __builtin_ctzll(eq) : 0;
#else
      __m256 scores[nvec];
      const __m256 tv = _mm256_set1_ps(target);
      for (int v = 0; v < nvec; ++v) {
        const int offset = v * kVec;
        const __m256 d = _mm256_loadu_ps(decoded + base + offset);
        const __m256 diff = _mm256_sub_ps(tv, d);
        __m256 score = _mm256_mul_ps(diff, diff);
        if (use_prev) {
          score = _mm256_add_ps(score, _mm256_loadu_ps(prev + prev_base + offset));
        }
        scores[v] = score;
      }
      __m256 reduced = scores[0];
      for (int v = 1; v < nvec; ++v) {
        reduced = _mm256_min_ps(reduced, scores[v]);
      }
      const __m128 lo = _mm256_castps256_ps128(reduced);
      const __m128 hi = _mm256_extractf128_ps(reduced, 1);
      __m128 pair = _mm_min_ps(lo, hi);
      pair = _mm_min_ps(pair, _mm_movehl_ps(pair, pair));
      pair = _mm_min_ps(pair, _mm_shuffle_ps(pair, pair, 1));
      const float best = _mm_cvtss_f32(pair);
      const __m256 bv = _mm256_set1_ps(best);
      uint64_t eq = 0;
      for (int v = 0; v < nvec; ++v) {
        const uint32_t bits = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(scores[v], bv, _CMP_EQ_OQ)));
        eq |= static_cast<uint64_t>(bits) << (kVec * v);
      }
      const int selected = eq ? __builtin_ctzll(eq) : 0;
#endif
      curr[p] = best;
      if (store) {
        back[p] = static_cast<uint8_t>(selected);
      }
    }
  }
#endif
}

}  // namespace CPTC_NS
