// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// One FITQ beam step, compiled once per ISA. fitq_cpu_encode.cpp includes this
// file (no include guard) with FITQ_ISA (0 scalar, 1 AVX2, 2 AVX-512),
// FITQ_NS and FITQ_TARGET defined. The SIMD paths evaluate 8 or 16 branches
// of a parent per vector and reproduce syav_cost / split_cost bit for bit.

namespace FITQ_NS {

#if FITQ_ISA == 2

struct SyavVec {
  __m512i lanek, inc, msk, bm, ex;
  __m512 t0, t1, t2, t3;
};

FITQ_TARGET static inline __m512 syav_e(__m512i r1, const SyavVec& c) {
  const __m512i m = _mm512_and_si512(r1, c.msk);
  const __m512i r = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(m, 4), m), r1);
  // (shifted & 0xFF << 15) | 0x43000000 = 128 + byte / 2, in one ternary-logic op.
  const __m512 f0 = _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_slli_epi32(r, 15), c.bm, c.ex, 0xEA));
  const __m512 f1 = _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_slli_epi32(r, 7), c.bm, c.ex, 0xEA));
  const __m512 f2 = _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_srli_epi32(r, 1), c.bm, c.ex, 0xEA));
  const __m512 f3 = _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_srli_epi32(r, 9), c.bm, c.ex, 0xEA));
  const __m512 d0 = _mm512_sub_ps(f0, c.t0), d1 = _mm512_sub_ps(f1, c.t1);
  const __m512 d2 = _mm512_sub_ps(f2, c.t2), d3 = _mm512_sub_ps(f3, c.t3);
  __m512 e = _mm512_mul_ps(d3, d3);
  e = _mm512_fmadd_ps(d2, d2, e);
  e = _mm512_fmadd_ps(d1, d1, e);
  return _mm512_fmadd_ps(d0, d0, e);
}

struct SplitVec {
  __m512 tab[4][4];  // error table of value v, entries [16q, 16q + 16)
  __m512i lane_a, lane_b, inc_a, inc_b, nib, bit5;
};

template <int FAM>
FITQ_TARGET static inline __m512 split_e(__m512i a, __m512i b, const SplitVec& c) {
  __m512i cw = _mm512_add_epi32(_mm512_and_si512(a, c.nib), _mm512_and_si512(_mm512_srli_epi32(a, 4), c.nib));
  if (FAM == 2) cw = _mm512_add_epi32(cw, _mm512_and_si512(b, c.nib));
  // vpermt2ps reads index bits [4:0] only, so value v needs just a shift.
  const __m512i idx[4] = {cw, _mm512_srli_epi32(cw, 8), _mm512_srli_epi32(cw, 16), _mm512_srli_epi32(cw, 24)};
  __m512 ev[4];
  for (int v = 0; v < 4; ++v) {
    const __m512 lo = _mm512_permutex2var_ps(c.tab[v][0], idx[v], c.tab[v][1]);
    if (FAM == 1) {
      ev[v] = lo;  // Q2 coarse values are <= 30
    } else {
      const __m512 hi = _mm512_permutex2var_ps(c.tab[v][2], idx[v], c.tab[v][3]);
      ev[v] = _mm512_mask_blend_ps(_mm512_test_epi32_mask(idx[v], c.bit5), lo, hi);
    }
  }
  return _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(ev[0], ev[1]), ev[2]), ev[3]);
}

// Offer the lanes of `hit` (bit i = branch j0 + i) to the parent's list.
FITQ_TARGET static inline void offer(uint32_t hit, const float* buf, int j0, uint32_t cval, uint32_t stride,
                                     ParentList& list) {
  while (hit) {
    const int i = __builtin_ctz(hit);
    hit &= hit - 1;
    list.consider(buf[i], cval + static_cast<uint32_t>(j0 + i) * stride);
  }
}

// Small per-parent caps (t2 and the split codes keep <= 4 children) select
// without branches: each cost becomes the u64 key (fp32 bits << 32) | branch,
// which orders exactly like (cost, branch) because costs are >= +0, and a
// lane-wise min/max network keeps every lane's P smallest keys. Each lane's
// P smallest contain all of that lane's share of the parent's P best, so the
// merge below is exact.
template <int P>
FITQ_TARGET static inline void network_insert(__m512i* lists, __m512i x) {
  for (int i = 0; i < P - 1; ++i) {
    const __m512i lo = _mm512_min_epu64(lists[i], x);
    x = _mm512_max_epu64(lists[i], x);
    lists[i] = lo;
  }
  lists[P - 1] = _mm512_min_epu64(lists[P - 1], x);
}

template <int FAM, int P>
FITQ_TARGET static inline void network_parent(uint32_t first, int count, uint32_t cval, uint32_t stride,
                                              const SyavVec& sy, const SplitVec& sp, const StepCtx& s,
                                              __m512i lane_stride, ParentList& list) {
  __m512i lists[P];
  for (int i = 0; i < P; ++i) lists[i] = _mm512_set1_epi64(-1);
  __m512i bv = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(cval)), lane_stride);
  const __m512i binc = _mm512_set1_epi32(static_cast<int>(16u * stride));
  __m512i a, b;
  if (FAM == 0) {
    a = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(first * s.k0)), sy.lanek);
    b = a;
  } else {
    a = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(first * s.k0)), sp.lane_a);
    b = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(first * s.k1)), sp.lane_b);
  }
  for (int j0 = 0; j0 < count; j0 += 16) {
    __m512 e;
    if (FAM == 0) {
      e = syav_e(a, sy);
      a = _mm512_add_epi32(a, sy.inc);
    } else {
      e = split_e<FAM>(a, b, sp);
      a = _mm512_add_epi32(a, sp.inc_a);
      b = _mm512_add_epi32(b, sp.inc_b);
    }
    const __m512i eb = _mm512_castps_si512(e);
    network_insert<P>(lists, _mm512_unpacklo_epi32(bv, eb));
    network_insert<P>(lists, _mm512_unpackhi_epi32(bv, eb));
    bv = _mm512_add_epi32(bv, binc);
  }
  alignas(64) uint64_t keys[P][8];
  for (int i = 0; i < P; ++i) _mm512_store_si512(reinterpret_cast<void*>(keys[i]), lists[i]);
  int pos[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  list.n = 0;
  for (int r = 0; r < list.cap; ++r) {
    int best = -1;
    uint64_t key = ~uint64_t{0};
    for (int l = 0; l < 8; ++l) {
      if (pos[l] < P && keys[pos[l]][l] < key) {
        key = keys[pos[l]][l];
        best = l;
      }
    }
    if (best < 0) break;
    const float cost = bits_to_float(static_cast<uint32_t>(key >> 32));
    if (!(cost < list.bound)) break;
    ++pos[best];
    list.items[list.n++] = Cand{cost, static_cast<uint32_t>(key)};
  }
}

#elif FITQ_ISA == 1

struct SyavVec {
  __m256i lanek, inc, msk, bm, ex;
  __m256 t0, t1, t2, t3;
};

FITQ_TARGET static inline __m256 syav_e(__m256i r1, const SyavVec& c) {
  const __m256i m = _mm256_and_si256(r1, c.msk);
  const __m256i r = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(m, 4), m), r1);
  const __m256 f0 = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(r, 15), c.bm), c.ex));
  const __m256 f1 = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(r, 7), c.bm), c.ex));
  const __m256 f2 = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(r, 1), c.bm), c.ex));
  const __m256 f3 = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(r, 9), c.bm), c.ex));
  const __m256 d0 = _mm256_sub_ps(f0, c.t0), d1 = _mm256_sub_ps(f1, c.t1);
  const __m256 d2 = _mm256_sub_ps(f2, c.t2), d3 = _mm256_sub_ps(f3, c.t3);
  __m256 e = _mm256_mul_ps(d3, d3);
  e = _mm256_fmadd_ps(d2, d2, e);
  e = _mm256_fmadd_ps(d1, d1, e);
  return _mm256_fmadd_ps(d0, d0, e);
}

struct SplitVec {
  __m256i lane_a, lane_b, inc_a, inc_b, nib, b63;
};

template <int FAM>
FITQ_TARGET static inline __m256 split_e(__m256i a, __m256i b, const SplitVec& c, const StepCtx& s) {
  __m256i cw = _mm256_add_epi32(_mm256_and_si256(a, c.nib), _mm256_and_si256(_mm256_srli_epi32(a, 4), c.nib));
  if (FAM == 2) cw = _mm256_add_epi32(cw, _mm256_and_si256(b, c.nib));
  const __m256 e0 = _mm256_i32gather_ps(s.err[0], _mm256_and_si256(cw, c.b63), 4);
  const __m256 e1 = _mm256_i32gather_ps(s.err[1], _mm256_and_si256(_mm256_srli_epi32(cw, 8), c.b63), 4);
  const __m256 e2 = _mm256_i32gather_ps(s.err[2], _mm256_and_si256(_mm256_srli_epi32(cw, 16), c.b63), 4);
  const __m256 e3 = _mm256_i32gather_ps(s.err[3], _mm256_srli_epi32(cw, 24), 4);
  return _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(e0, e1), e2), e3);
}

FITQ_TARGET static inline void offer(uint32_t hit, const float* buf, int j0, uint32_t cval, uint32_t stride,
                                     ParentList& list) {
  while (hit) {
    const int i = __builtin_ctz(hit);
    hit &= hit - 1;
    list.consider(buf[i], cval + static_cast<uint32_t>(j0 + i) * stride);
  }
}

#endif

// Expand every survivor (ws.state / ws.cost) and select the next beam.
// Branches of a parent are b = cval + j * stride, j in [0, count): pass-2
// tail steps fix the branch's low bits to the prefix.
template <int FAM>
FITQ_TARGET int beam_step(const Params& p, const StepCtx& s, Workspace& ws, int n_surv, uint32_t cmask,
                          uint32_t cval, uint32_t* bp_out) {
  const int width = __builtin_popcount(cmask);
  const uint32_t stride = 1u << width;
  const int count = (1 << p.kS) >> width;
  const int cap = std::min(p.per_parent, count);
  ws.n_pool = 0;
  float g = kInf;  // keep-th best finished total so far
  ParentList list;

#if FITQ_ISA == 2
  constexpr int kVec = 16;
  alignas(64) float buf[32];
  const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  SyavVec sy;
  SplitVec sp;
  const __m512i lane_stride = _mm512_mullo_epi32(lane, _mm512_set1_epi32(static_cast<int>(stride)));
  if (FAM == 0) {
    sy.lanek = _mm512_mullo_epi32(lane, _mm512_set1_epi32(static_cast<int>(stride * s.k0)));
    sy.inc = _mm512_set1_epi32(static_cast<int>(16u * stride * s.k0));
    sy.msk = _mm512_set1_epi32(static_cast<int>(0x87878787u));
    sy.bm = _mm512_set1_epi32(0x007F8000);
    sy.ex = _mm512_set1_epi32(0x43000000);
    sy.t0 = _mm512_set1_ps(s.t[0]);
    sy.t1 = _mm512_set1_ps(s.t[1]);
    sy.t2 = _mm512_set1_ps(s.t[2]);
    sy.t3 = _mm512_set1_ps(s.t[3]);
  } else {
    for (int v = 0; v < 4; ++v)
      for (int k = 0; k < 4; ++k) sp.tab[v][k] = _mm512_load_ps(s.err[v] + 16 * k);
    sp.lane_a = _mm512_mullo_epi32(lane, _mm512_set1_epi32(static_cast<int>(stride * s.k0)));
    sp.lane_b = _mm512_mullo_epi32(lane, _mm512_set1_epi32(static_cast<int>(stride * s.k1)));
    sp.inc_a = _mm512_set1_epi32(static_cast<int>(16u * stride * s.k0));
    sp.inc_b = _mm512_set1_epi32(static_cast<int>(16u * stride * s.k1));
    sp.nib = _mm512_set1_epi32(0x0F0F0F0F);
    sp.bit5 = _mm512_set1_epi32(0x20);
  }
#elif FITQ_ISA == 1
  constexpr int kVec = 8;
  alignas(32) float buf[8];
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  SyavVec sy;
  SplitVec sp;
  if (FAM == 0) {
    sy.lanek = _mm256_mullo_epi32(lane, _mm256_set1_epi32(static_cast<int>(stride * s.k0)));
    sy.inc = _mm256_set1_epi32(static_cast<int>(8u * stride * s.k0));
    sy.msk = _mm256_set1_epi32(static_cast<int>(0x87878787u));
    sy.bm = _mm256_set1_epi32(0x007F8000);
    sy.ex = _mm256_set1_epi32(0x43000000);
    sy.t0 = _mm256_set1_ps(s.t[0]);
    sy.t1 = _mm256_set1_ps(s.t[1]);
    sy.t2 = _mm256_set1_ps(s.t[2]);
    sy.t3 = _mm256_set1_ps(s.t[3]);
  } else {
    sp.lane_a = _mm256_mullo_epi32(lane, _mm256_set1_epi32(static_cast<int>(stride * s.k0)));
    sp.lane_b = _mm256_mullo_epi32(lane, _mm256_set1_epi32(static_cast<int>(stride * s.k1)));
    sp.inc_a = _mm256_set1_epi32(static_cast<int>(8u * stride * s.k0));
    sp.inc_b = _mm256_set1_epi32(static_cast<int>(8u * stride * s.k1));
    sp.nib = _mm256_set1_epi32(0x0F0F0F0F);
    sp.b63 = _mm256_set1_epi32(63);
  }
#else
  constexpr int kVec = 1 << 30;  // scalar loop only
#endif

  for (int par = 0; par < n_surv; ++par) {
    const float pc = ws.cost[par];
    const float bound = parent_bound(g, pc);
    if (!(bound > 0.f)) continue;
    list.reset(cap, bound);
    const uint32_t x0 = (ws.state[par] << p.kS) & p.mask;
    const uint32_t first = x0 + cval;
    if (count < kVec) {
      for (int j = 0; j < count; ++j) {
        const uint32_t b = cval + static_cast<uint32_t>(j) * stride;
        list.consider(FAM == 0 ? syav_cost(x0 | b, s) : split_cost(x0 | b, s, FAM), b);
      }
    } else {
#if FITQ_ISA == 2
      __m512 thr = _mm512_set1_ps(list.thr);
      if (cap <= 4) {
        switch (cap) {
          case 1: network_parent<FAM, 1>(first, count, cval, stride, sy, sp, s, lane_stride, list); break;
          case 2: network_parent<FAM, 2>(first, count, cval, stride, sy, sp, s, lane_stride, list); break;
          case 3: network_parent<FAM, 3>(first, count, cval, stride, sy, sp, s, lane_stride, list); break;
          default: network_parent<FAM, 4>(first, count, cval, stride, sy, sp, s, lane_stride, list); break;
        }
      } else if (FAM == 0) {
        __m512i r1 = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(first * s.k0)), sy.lanek);
        if (count == 16) {
          const __m512 e = syav_e(r1, sy);
          const uint32_t hit = _mm512_cmp_ps_mask(e, thr, _CMP_LT_OQ);
          if (hit) {
            _mm512_store_ps(buf, e);
            offer(hit, buf, 0, cval, stride, list);
          }
        } else {
          for (int j0 = 0; j0 < count; j0 += 32) {
            const __m512i r1b = _mm512_add_epi32(r1, sy.inc);
            const __m512 ea = syav_e(r1, sy);
            const __m512 eb = syav_e(r1b, sy);
            r1 = _mm512_add_epi32(r1b, sy.inc);
            const uint32_t hit = static_cast<uint32_t>(_mm512_cmp_ps_mask(ea, thr, _CMP_LT_OQ)) |
                                 (static_cast<uint32_t>(_mm512_cmp_ps_mask(eb, thr, _CMP_LT_OQ)) << 16);
            if (hit) {
              _mm512_store_ps(buf, ea);
              _mm512_store_ps(buf + 16, eb);
              offer(hit, buf, j0, cval, stride, list);
              thr = _mm512_set1_ps(list.thr);
            }
          }
        }
      } else {
        __m512i a = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(first * s.k0)), sp.lane_a);
        __m512i b = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(first * s.k1)), sp.lane_b);
        if (count == 16) {
          const __m512 e = split_e<FAM>(a, b, sp);
          const uint32_t hit = _mm512_cmp_ps_mask(e, thr, _CMP_LT_OQ);
          if (hit) {
            _mm512_store_ps(buf, e);
            offer(hit, buf, 0, cval, stride, list);
          }
        } else {
          for (int j0 = 0; j0 < count; j0 += 32) {
            const __m512i a2 = _mm512_add_epi32(a, sp.inc_a);
            const __m512i b2 = _mm512_add_epi32(b, sp.inc_b);
            const __m512 ea = split_e<FAM>(a, b, sp);
            const __m512 eb = split_e<FAM>(a2, b2, sp);
            a = _mm512_add_epi32(a2, sp.inc_a);
            b = _mm512_add_epi32(b2, sp.inc_b);
            const uint32_t hit = static_cast<uint32_t>(_mm512_cmp_ps_mask(ea, thr, _CMP_LT_OQ)) |
                                 (static_cast<uint32_t>(_mm512_cmp_ps_mask(eb, thr, _CMP_LT_OQ)) << 16);
            if (hit) {
              _mm512_store_ps(buf, ea);
              _mm512_store_ps(buf + 16, eb);
              offer(hit, buf, j0, cval, stride, list);
              thr = _mm512_set1_ps(list.thr);
            }
          }
        }
      }
#elif FITQ_ISA == 1
      __m256 thr = _mm256_set1_ps(list.thr);
      __m256i a, b;
      if (FAM == 0) {
        a = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(first * s.k0)), sy.lanek);
        b = a;
      } else {
        a = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(first * s.k0)), sp.lane_a);
        b = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(first * s.k1)), sp.lane_b);
      }
      for (int j0 = 0; j0 < count; j0 += 8) {
        __m256 e;
        if (FAM == 0) {
          e = syav_e(a, sy);
          a = _mm256_add_epi32(a, sy.inc);
        } else {
          e = split_e<FAM>(a, b, sp, s);
          a = _mm256_add_epi32(a, sp.inc_a);
          b = _mm256_add_epi32(b, sp.inc_b);
        }
        const uint32_t hit = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(e, thr, _CMP_LT_OQ)));
        if (hit) {
          _mm256_store_ps(buf, e);
          offer(hit, buf, j0, cval, stride, list);
          thr = _mm256_set1_ps(list.thr);
        }
      }
#endif
    }
    g = flush_parent(p, ws, list, par, pc);
  }
  return finish_step(p, ws, bp_out);
}

}  // namespace FITQ_NS
