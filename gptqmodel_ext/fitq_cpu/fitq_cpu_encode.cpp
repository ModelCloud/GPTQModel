// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// FITQ trellis encoder for CPUs. Same algorithm and outputs as the CUDA/HIP
// kernel in gptqmodel_ext/fitq/fitq_encode.cu (and `encode_rings_reference`
// in gptqmodel/quantization/fitq_codec.py):
//
//   * Two passes per ring. Pass 1 warms the beam up on the ring's last
//     `warmup` steps from state 0, resets the costs, runs the whole ring and
//     reads the prefix (the final L - kS trellis bits of the best path).
//     Pass 2 starts from the prefix and forces the last steps to write it
//     again (tail-biting).
//   * Every survivor expands all 2^kS branches and keeps its best
//     `per_parent` children; the best `keep` candidates overall survive.
//
// Both selections are exact (ties break on the lower candidate id; the GPU
// kernel caps each lane's share of a parent's children instead). One exact
// pruning makes the CPU fast: once `keep` finished candidates exist, a branch
// whose step cost cannot beat the current `keep`-th total is rejected by a
// single vector compare. Survivors are expanded in roughly ascending cost
// order (an O(keep) bucket pass, not a sort) so that bound tightens early.
//
// Rings are encoded in parallel (at::parallel_for). The beam step is compiled
// three times from fitq_cpu_beam.h: AVX-512, AVX2 and portable scalar, picked
// at run time. All three compute bit-identical costs, so the output depends on
// neither the ISA nor the thread count.

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define FITQ_CPU_X86 1
#else
#define FITQ_CPU_X86 0
#endif

namespace fitq_cpu {
namespace {

constexpr uint32_t kSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
constexpr int kMaxSteps = 64;
constexpr int kMaxPerParent = 32;
constexpr int kTable = 64;  // coarse lane values are <= 45
constexpr int kMaxBuckets = 256;
constexpr float kInf = std::numeric_limits<float>::infinity();
// Targets are clamped to +-2^20 in the q domain so no cost can overflow fp32.
constexpr float kTargetLimit = 1048576.f;

enum Isa : int { kScalar = 0, kAvx2 = 1, kAvx512 = 2 };

struct Params {
  int L;
  int kS;
  int family;  // 0 = SyAv, 1 = split Q2, 2 = split Q3
  int sc;
  int delta;
  int f_bits;
  int keep;
  int per_parent;
  int n_steps;
  int warmup;
  int words_coarse;
  int words_total;
  uint32_t mask;
};

// Per-step constants. Targets are mapped to 128 + t/2 like the GPU kernel, so
// a stored byte q compares as the exact fp32 value 128 + q/2 (built from its
// bits) and every squared error is (q - t)^2 / 4.
struct alignas(64) StepCtx {
  float err[4][kTable];     // split codes: best squared error of value v for coarse lane value c
  uint8_t fine[4][kTable];  // split codes: the fine value that achieves it
  float t[4];
  uint32_t k0;              // SyAv multiplier, or the split K0
  uint32_t k1;              // split K1 (Q3)
};

struct Cand {
  float cost;
  uint32_t id;  // (parent << kS) | branch, or the branch alone inside a parent list
};

inline bool cand_less(const Cand& a, const Cand& b) {
  return a.cost < b.cost || (a.cost == b.cost && a.id < b.id);
}

inline float bits_to_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// 128 + byte_v(word) / 2, exactly.
inline float half_byte(uint32_t word, int v) {
  const uint32_t lane = v < 2 ? ((word << (15 - 8 * v)) & 0x007F8000u) : ((word >> (8 * v - 15)) & 0x007F8000u);
  return bits_to_float(0x43000000u | lane);
}

inline uint32_t syav_word(uint32_t x, uint32_t k) {
  const uint32_t r1 = x * k;
  const uint32_t m = r1 & 0x87878787u;
  return (m << 4) + m + r1;  // (r1 & M) * 0x11 + r1
}

inline uint32_t coarse_word(uint32_t x, uint32_t k0, uint32_t k1, int family) {
  const uint32_t a = x * k0;
  uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  if (family == 2) c += (x * k1) & 0x0F0F0F0Fu;
  return c;
}

// The reference cost of one candidate. The SIMD paths reproduce these exact
// fp32 operations in this order.
inline float syav_cost(uint32_t x, const StepCtx& s) {
  const uint32_t r = syav_word(x, s.k0);
  const float d0 = half_byte(r, 0) - s.t[0];
  const float d1 = half_byte(r, 1) - s.t[1];
  const float d2 = half_byte(r, 2) - s.t[2];
  const float d3 = half_byte(r, 3) - s.t[3];
  float e = d3 * d3;
  e = std::fma(d2, d2, e);
  e = std::fma(d1, d1, e);
  return std::fma(d0, d0, e);
}

inline float split_cost(uint32_t x, const StepCtx& s, int family) {
  const uint32_t c = coarse_word(x, s.k0, s.k1, family);
  float e = s.err[0][c & 63u] + s.err[1][(c >> 8) & 63u];
  e = e + s.err[2][(c >> 16) & 63u];
  return e + s.err[3][(c >> 24) & 63u];
}

// Fine bits in closed form (the GPU kernel's formula), tabulated over the
// coarse lane value: f = clamp(rint((t - base) / (delta/2)), 0, 2^f_bits - 1).
void build_step(const Params& p, const float* mapped, int step, StepCtx& s) {
  const int phase = step & 3;
  for (int v = 0; v < 4; ++v) s.t[v] = mapped[4 * step + v];
  if (p.family == 0) {
    s.k0 = kSyAv[phase];
    s.k1 = 0u;
    return;
  }
  s.k0 = kK0[phase];
  s.k1 = kK1[phase];
  const float fmax = static_cast<float>((1 << p.f_bits) - 1);
  const float half_delta = 0.5f * static_cast<float>(p.delta);
  const float inv_half_delta = 1.f / half_delta;
  const float half_sc = 0.5f * static_cast<float>(p.sc);
  for (int v = 0; v < 4; ++v) {
    for (int c = 0; c < kTable; ++c) {
      const float base = std::fma(half_sc, static_cast<float>(c), 128.f);
      float f = std::nearbyint((s.t[v] - base) * inv_half_delta);
      f = std::min(std::max(f, 0.f), fmax);
      const float d = std::fma(half_delta, f, base) - s.t[v];
      s.err[v][c] = d * d;
      s.fine[v][c] = static_cast<uint8_t>(f);
    }
  }
}

// Bits [first, total) of the trellis stream must equal `prefix` in pass 2.
// They are always the low `width` bits of a step's branch.
inline void step_constraint(const Params& p, int step, uint32_t prefix, uint32_t* cmask, uint32_t* cval) {
  const int total = p.n_steps * p.kS;
  const int first = total - (p.L - p.kS);
  const int lo = step * p.kS, hi = (step + 1) * p.kS;
  const int a = std::max(lo, first);
  const int b = std::min(hi, total);
  if (a >= b) {
    *cmask = 0u;
    *cval = 0u;
    return;
  }
  const int width = b - a;
  const uint32_t wmask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
  *cmask = wmask;
  *cval = (prefix >> (total - b)) & wmask;
}

// A parent's best children, ascending by (cost, branch). Branches arrive in
// ascending order, so a strict comparison keeps the lower branch on ties.
struct ParentList {
  Cand items[kMaxPerParent];
  int n = 0;
  int cap = 1;
  float bound = kInf;  // children must cost less than this to matter beam-wide
  float thr = kInf;    // min(bound, cost of the cap-th child)

  inline void reset(int capacity, float bound_) {
    n = 0;
    cap = capacity;
    bound = bound_;
    thr = bound_;
  }

  inline void consider(float e, uint32_t b) {
    if (!(e < thr)) return;
    int i = n < cap ? n : cap - 1;
    while (i > 0 && items[i - 1].cost > e) {
      items[i] = items[i - 1];
      --i;
    }
    items[i] = Cand{e, b};
    if (n < cap) ++n;
    if (n == cap) thr = std::min(bound, items[cap - 1].cost);
  }
};

// Per-thread beam state, reused across the rings of a chunk.
struct Workspace {
  std::vector<uint32_t> state, next_state;
  std::vector<float> cost, next_cost;
  std::vector<Cand> pool;  // max-heap of the step's candidates
  int n_pool = 0;
  std::vector<int> order;
  std::vector<uint32_t> backptr;  // n_steps * keep
  std::vector<StepCtx> steps;
  int counts[kMaxBuckets + 1];
  float mapped[4 * kMaxSteps];

  explicit Workspace(const Params& p)
      : state(p.keep), next_state(p.keep), cost(p.keep), next_cost(p.keep), order(p.keep),
        pool(p.keep), backptr(static_cast<size_t>(p.n_steps) * p.keep), steps(p.n_steps) {}
};

// The step's best `keep` candidates so far: a binary max-heap on (cost, id),
// so its top is the current keep-th best total once it is full.
inline void heap_sift_down(Cand* h, int n, int i) {
  const Cand x = h[i];
  for (;;) {
    int c = 2 * i + 1;
    if (c >= n) break;
    if (c + 1 < n && cand_less(h[c], h[c + 1])) ++c;
    if (!cand_less(x, h[c])) break;
    h[i] = h[c];
    i = c;
  }
  h[i] = x;
}

inline void heap_push(Cand* h, int& n, int keep, const Cand& x) {
  if (n < keep) {
    int i = n++;
    while (i > 0) {
      const int parent = (i - 1) >> 1;
      if (!cand_less(h[parent], x)) break;
      h[i] = h[parent];
      i = parent;
    }
    h[i] = x;
  } else if (cand_less(x, h[0])) {
    h[0] = x;
    heap_sift_down(h, n, 0);
  }
}

// Offer a finished parent's children to the step's heap; returns the new
// pruning total g (the keep-th best so far, +inf until `keep` exist).
inline float flush_parent(const Params& p, Workspace& ws, const ParentList& list, int par, float pc) {
  const uint32_t pid = static_cast<uint32_t>(par) << p.kS;
  Cand* heap = ws.pool.data();
  for (int i = 0; i < list.n; ++i) heap_push(heap, ws.n_pool, p.keep, Cand{pc + list.items[i].cost, pid | list.items[i].id});
  return ws.n_pool < p.keep ? kInf : heap[0].cost;
}

// Select the step's `keep` best candidates and make them the new survivors:
// the best one first, the rest bucketed by cost (ascending up to the bucket
// width), so the next step meets cheap parents first.
int finish_step(const Params& p, Workspace& ws, uint32_t* bp_out) {
  const Cand* pool = ws.pool.data();
  const int n_new = ws.n_pool;
  int best = 0;
  float lo = pool[0].cost, hi = pool[0].cost;
  for (int j = 1; j < n_new; ++j) {
    if (cand_less(pool[j], pool[best])) best = j;
    lo = std::min(lo, pool[j].cost);
    hi = std::max(hi, pool[j].cost);
  }
  const int buckets = std::max(1, std::min(kMaxBuckets, n_new / 4));
  const float scale = hi > lo ? static_cast<float>(buckets) / (hi - lo) : 0.f;
  int* counts = ws.counts;
  std::fill(counts, counts + buckets + 1, 0);
  auto bucket_of = [&](float c) {
    const int k = static_cast<int>((c - lo) * scale);
    return std::min(std::max(k, 0), buckets - 1);
  };
  for (int j = 0; j < n_new; ++j) ++counts[bucket_of(pool[j].cost) + 1];
  for (int k = 0; k < buckets; ++k) counts[k + 1] += counts[k];
  for (int j = 0; j < n_new; ++j) ws.order[counts[bucket_of(pool[j].cost)]++] = j;
  for (int j = 0; j < n_new; ++j) {
    if (ws.order[j] == best) {
      std::swap(ws.order[j], ws.order[0]);
      break;
    }
  }
  const uint32_t bmask = (1u << p.kS) - 1u;
  for (int j = 0; j < n_new; ++j) {
    const Cand& c = pool[ws.order[j]];
    ws.next_state[j] = ((ws.state[c.id >> p.kS] << p.kS) | (c.id & bmask)) & p.mask;
    ws.next_cost[j] = c.cost;
    if (bp_out) bp_out[j] = c.id;
  }
  std::swap(ws.state, ws.next_state);
  std::swap(ws.cost, ws.next_cost);
  return n_new;
}

// The pruning bound for a parent of cost `pc`: pc + e < g  <=>  e < g - pc,
// with a little slack against rounding. Returns 0 when nothing can qualify.
inline float parent_bound(float g, float pc) {
  if (!(g < kInf)) return kInf;
  const float bound = (g - pc) + (std::fabs(g) * 1e-6f + 1e-30f);
  return bound > 0.f ? bound : 0.f;
}

}  // namespace

// ---- per-ISA beam steps -----------------------------------------------------

#define FITQ_ISA 0
#define FITQ_NS isa_scalar
#define FITQ_TARGET
#include "fitq_cpu_beam.h"
#undef FITQ_ISA
#undef FITQ_NS
#undef FITQ_TARGET

#if FITQ_CPU_X86
#define FITQ_ISA 1
#define FITQ_NS isa_avx2
#define FITQ_TARGET __attribute__((target("avx2,fma")))
#include "fitq_cpu_beam.h"
#undef FITQ_ISA
#undef FITQ_NS
#undef FITQ_TARGET

#define FITQ_ISA 2
#define FITQ_NS isa_avx512
#define FITQ_TARGET __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")))
#include "fitq_cpu_beam.h"
#undef FITQ_ISA
#undef FITQ_NS
#undef FITQ_TARGET
#endif

namespace {

#if FITQ_CPU_X86
bool cpu_has_avx2() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }

bool cpu_has_avx512() {
  return cpu_has_avx2() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
}
#else
bool cpu_has_avx2() { return false; }
bool cpu_has_avx512() { return false; }
#endif

// GPTQMODEL_FITQ_CPU_ISA=scalar|avx2 caps the path (for testing).
int best_isa() {
  const char* env = std::getenv("GPTQMODEL_FITQ_CPU_ISA");
  int cap = kAvx512;
  if (env != nullptr) {
    const std::string v(env);
    if (v == "scalar") cap = kScalar;
    else if (v == "avx2") cap = kAvx2;
  }
  if (cap >= kAvx512 && cpu_has_avx512()) return kAvx512;
  if (cap >= kAvx2 && cpu_has_avx2()) return kAvx2;
  return kScalar;
}

using StepFn = int (*)(const Params&, const StepCtx&, Workspace&, int, uint32_t, uint32_t, uint32_t*);

StepFn select_step(int isa, int family) {
#if FITQ_CPU_X86
  if (isa == kAvx512) {
    return family == 0 ? isa_avx512::beam_step<0> : (family == 1 ? isa_avx512::beam_step<1> : isa_avx512::beam_step<2>);
  }
  if (isa == kAvx2) {
    return family == 0 ? isa_avx2::beam_step<0> : (family == 1 ? isa_avx2::beam_step<1> : isa_avx2::beam_step<2>);
  }
#endif
  return family == 0 ? isa_scalar::beam_step<0> : (family == 1 ? isa_scalar::beam_step<1> : isa_scalar::beam_step<2>);
}

void encode_ring(const Params& p, StepFn beam_step, Workspace& ws, const float* targets, int32_t* words,
                 uint8_t* q) {
  const int n_values = 4 * p.n_steps;
  for (int i = 0; i < n_values; ++i) {
    const float t = std::min(std::max(targets[i], -kTargetLimit), kTargetLimit);
    ws.mapped[i] = std::fma(0.5f, t, 128.f);
  }
  for (int step = 0; step < p.n_steps; ++step) build_step(p, ws.mapped, step, ws.steps[step]);
  const int overlap = p.L - p.kS;
  const uint32_t omask = overlap >= 32 ? 0xFFFFFFFFu : ((1u << overlap) - 1u);

  // Pass 1: warm up on the last `warmup` steps from state 0, then the whole ring.
  ws.state[0] = 0u;
  ws.cost[0] = 0.f;
  int n_surv = 1;
  for (int it = 0; it < p.warmup + p.n_steps; ++it) {
    const int step = it < p.warmup ? (p.n_steps - p.warmup + it) : (it - p.warmup);
    // Restart the costs at the ring start so the warm-up does not bias selection.
    if (it == p.warmup) std::fill(ws.cost.begin(), ws.cost.begin() + n_surv, 0.f);
    n_surv = beam_step(p, ws.steps[step], ws, n_surv, 0u, 0u, nullptr);
  }
  const uint32_t prefix = ws.state[0] & omask;

  // Pass 2: start from the prefix and force the ring's last bits back to it.
  ws.state[0] = prefix;
  ws.cost[0] = 0.f;
  n_surv = 1;
  for (int step = 0; step < p.n_steps; ++step) {
    uint32_t cmask = 0u, cval = 0u;
    step_constraint(p, step, prefix, &cmask, &cval);
    n_surv = beam_step(p, ws.steps[step], ws, n_surv, cmask, cval,
                       ws.backptr.data() + static_cast<size_t>(step) * p.keep);
  }

  // Backtrack from the best survivor (index 0).
  uint32_t chosen[kMaxSteps];
  uint32_t slot = 0u;
  for (int step = p.n_steps - 1; step >= 0; --step) {
    const uint32_t id = ws.backptr[static_cast<size_t>(step) * p.keep + slot];
    chosen[step] = id & ((1u << p.kS) - 1u);
    slot = id >> p.kS;
  }
  // Trellis stream words, MSB-first; pad bits stay zero.
  uint32_t acc = 0u;
  int acc_bits = 0, wi = 0;
  for (int step = 0; step < p.n_steps; ++step) {
    for (int j = p.kS - 1; j >= 0; --j) {
      acc = (acc << 1) | ((chosen[step] >> j) & 1u);
      if (++acc_bits == 32) {
        words[wi++] = static_cast<int32_t>(acc);
        acc = 0u;
        acc_bits = 0;
      }
    }
  }
  if (acc_bits) words[wi++] = static_cast<int32_t>(acc << (32 - acc_bits));
  // Replay the path: stored values and per-step fine words.
  uint32_t fine_steps[kMaxSteps];
  uint32_t state = prefix;
  for (int step = 0; step < p.n_steps; ++step) {
    state = ((state << p.kS) | chosen[step]) & p.mask;
    const StepCtx& s = ws.steps[step];
    uint32_t r;
    if (p.family == 0) {
      r = syav_word(state, s.k0);
      fine_steps[step] = 0u;
    } else {
      const uint32_t c = coarse_word(state, s.k0, s.k1, p.family);
      uint32_t fine = 0u;
      for (int v = 0; v < 4; ++v) fine |= static_cast<uint32_t>(s.fine[v][(c >> (8 * v)) & 63u]) << (8 * v);
      r = static_cast<uint32_t>(p.sc) * c + static_cast<uint32_t>(p.delta) * fine;
      fine_steps[step] = fine;
    }
    for (int v = 0; v < 4; ++v) q[4 * step + v] = static_cast<uint8_t>((r >> (8 * v)) & 255u);
  }
  if (p.family != 0) {
    int32_t* wf = words + p.words_coarse;
    if (p.f_bits == 2) {
      for (int g = 0; g < p.n_steps / 4; ++g) {
        uint32_t u = 0u;
        for (int k = 0; k < 4; ++k) u |= fine_steps[4 * g + k] << (2 * k);
        wf[g] = static_cast<int32_t>(u);
      }
    } else if (p.f_bits == 4) {
      for (int g = 0; g < p.n_steps / 2; ++g) {
        wf[g] = static_cast<int32_t>(fine_steps[2 * g] | (fine_steps[2 * g + 1] << 4));
      }
    } else {
      for (int g = 0; g < p.n_steps / 8; ++g) {
        const uint32_t* f = fine_steps + 8 * g;
        const uint32_t u0 = f[0] | (f[1] << 3) | ((f[6] & 0x03030303u) << 6);
        const uint32_t u1 = f[2] | (f[3] << 3) | ((f[6] & 0x04040404u) << 4) | ((f[7] & 0x01010101u) << 7);
        const uint32_t u2 = f[4] | (f[5] << 3) | ((f[7] & 0x06060606u) << 5);
        wf[3 * g] = static_cast<int32_t>(u0);
        wf[3 * g + 1] = static_cast<int32_t>(u1);
        wf[3 * g + 2] = static_cast<int32_t>(u2);
      }
    }
  }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> encode(const at::Tensor& targets_in, int64_t L, int64_t kS, int64_t family,
                                          int64_t sc, int64_t delta, int64_t f_bits, int64_t keep,
                                          int64_t per_parent, int64_t warmup, int64_t isa) {
  TORCH_CHECK(targets_in.device().is_cpu() && targets_in.dim() == 2,
              "FITQ CPU encode: targets must be a CPU [rings, values] tensor");
  const at::Tensor targets = targets_in.to(at::kFloat).contiguous();
  const int64_t n_values = targets.size(1);
  TORCH_CHECK(n_values > 0 && n_values % 32 == 0 && n_values <= 4 * kMaxSteps,
              "FITQ CPU encode: rings hold 32*m <= 256 values");
  TORCH_CHECK(L >= 8 && L <= 32 && kS >= 1 && kS <= 12 && kS < L, "FITQ CPU encode: invalid L/kS");
  TORCH_CHECK(family >= 0 && family <= 2, "FITQ CPU encode: invalid code family");
  TORCH_CHECK(family == 0 || (f_bits >= 2 && f_bits <= 4 && delta > 0 && sc > 0),
              "FITQ CPU encode: invalid split-trellis constants");
  TORCH_CHECK(family == 0 || sc * (family == 1 ? 30 : 45) + delta * ((1 << f_bits) - 1) <= 255,
              "FITQ CPU encode: split-trellis values exceed a byte");
  TORCH_CHECK(keep >= 1 && keep <= 2048, "FITQ CPU encode: keep must be in [1, 2048]");
  TORCH_CHECK(per_parent >= 1 && per_parent <= kMaxPerParent, "FITQ CPU encode: per_parent must be in [1, 32]");
  const int n_steps = static_cast<int>(n_values / 4);
  TORCH_CHECK(warmup >= 0 && warmup <= n_steps, "FITQ CPU encode: warmup exceeds the ring");
  TORCH_CHECK(!at::isnan(targets).any().item<bool>(), "FITQ CPU encode: targets contain NaN");

  Params p{};
  p.L = static_cast<int>(L);
  p.kS = static_cast<int>(kS);
  p.family = static_cast<int>(family);
  p.sc = static_cast<int>(sc);
  p.delta = static_cast<int>(delta);
  p.f_bits = static_cast<int>(f_bits);
  p.keep = static_cast<int>(keep);
  p.per_parent = static_cast<int>(std::min<int64_t>(per_parent, int64_t{1} << kS));
  p.n_steps = n_steps;
  p.warmup = static_cast<int>(warmup);
  p.words_coarse = (n_steps * p.kS + 31) / 32;
  p.words_total = p.words_coarse + (family == 0 ? 0 : (n_steps * 4 * p.f_bits) / 32);
  p.mask = p.L >= 32 ? 0xFFFFFFFFu : ((1u << p.L) - 1u);

  const int64_t rings = targets.size(0);
  auto words = at::zeros({rings, p.words_total}, targets.options().dtype(at::kInt));
  auto q = at::empty({rings, n_values}, targets.options().dtype(at::kByte));
  if (rings == 0) return {words, q};

  const int chosen_isa = isa < 0 ? best_isa() : std::min<int>(static_cast<int>(isa), best_isa());
  const StepFn beam_step = select_step(chosen_isa, p.family);
  const float* tp = targets.data_ptr<float>();
  int32_t* wp = words.data_ptr<int32_t>();
  uint8_t* qp = q.data_ptr<uint8_t>();
  // Ring costs vary with how early the pruning bound tightens, so workers pull
  // rings from a shared counter instead of taking fixed slices. Each worker
  // owns one Workspace (O(keep * n_steps)), so memory does not grow with rings.
  const int64_t workers = std::min<int64_t>(rings, std::max(1, at::get_num_threads()));
  std::atomic<int64_t> next{0};
  at::parallel_for(0, workers, 1, [&](int64_t begin, int64_t end) {
    if (begin >= end) return;
    Workspace ws(p);
    for (int64_t r = next.fetch_add(1, std::memory_order_relaxed); r < rings;
         r = next.fetch_add(1, std::memory_order_relaxed)) {
      encode_ring(p, beam_step, ws, tp + r * n_values, wp + r * p.words_total, qp + r * n_values);
    }
  });
  return {words, q};
}

int64_t isa() { return best_isa(); }

}  // namespace fitq_cpu
