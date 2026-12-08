// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// One CPTC Viterbi step, compiled once per ISA. cptc_cpu_encode.cpp includes
// this header with CPTC_ISA/CPTC_NS/CPTC_TARGET for scalar, AVX2 and AVX-512.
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
