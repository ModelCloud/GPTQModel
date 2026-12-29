// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// FITQ trellis encoder: one thread block per ring (a 16x16 tile = 256 values).
// The FITQ format (https://github.com/Morrowmake/fitq, FORMAT.md, CC BY 4.0)
// fixes only the decoder; this tail-biting beam search is GPT-QModel's own and
// must agree with `encode_rings_reference` in gptqmodel/quantization/fitq_codec.py
// up to the per-parent candidate cap (`kPerLane` / `per_parent`).

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>

// Full wave32 mask: HIP's *_sync builtins take a 64-bit mask, CUDA's a 32-bit one.
#if defined(__HIP_PLATFORM_AMD__)
#define FITQ_FULL_MASK 0xffffffffull
#else
#define FITQ_FULL_MASK 0xffffffffu
#endif

namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int kPerLane = 4;
constexpr int kMaxSteps = 64;
constexpr int kRingValues = 256;
constexpr int64_t kBackptrBudgetBytes = 64LL << 20;

__constant__ uint32_t kSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
__constant__ uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__constant__ uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct EncParams {
  int L;          // trellis window bits
  int kS;         // trellis bits per step (kS_c for split codes)
  int family;     // 0 = SyAv, 1 = split Q2, 2 = split Q3
  int sc;
  int delta;
  int f_bits;
  int keep;
  int per_parent;
  int n_cand;     // power of two >= keep * per_parent
  int n_steps;
  int warmup;
  int words_coarse;
  int words_total;
};

__device__ __forceinline__ float shfl_xor_f(float v, int m) {
  return __shfl_xor_sync(FITQ_FULL_MASK, v, m, kWarp);
}

__device__ __forceinline__ int shfl_xor_i(int v, int m) {
  return __shfl_xor_sync(FITQ_FULL_MASK, v, m, kWarp);
}

__device__ __forceinline__ uint32_t lmask(int L) { return L >= 32 ? 0xFFFFFFFFu : ((1u << L) - 1u); }

__device__ __forceinline__ uint32_t coarse_word(uint32_t x, int phase, int family) {
  const uint32_t a = x * kK0[phase];
  uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  if (family == 2) {
    const uint32_t b = x * kK1[phase];
    c += b & 0x0F0F0F0Fu;
  }
  return c;
}

// Exact byte -> float without I2F: 0x43000000 | (byte << 15) is the fp32 value 128 + byte/2.
// Targets are pre-mapped to 128 + t/2, so every squared error is (q - t)^2 / 4; the
// common factor does not change the search.
__device__ __forceinline__ float half_byte(uint32_t word, int v) {
  const uint32_t lane_bits = v < 2 ? ((word << (15 - 8 * v)) & (0xFFu << 15)) : ((word >> (8 * v - 15)) & (0xFFu << 15));
  return __uint_as_float(0x43000000u | lane_bits);
}

// Error of one step's 4 values against mapped targets (128 + t/2); fills fine lanes for split codes.
__device__ __forceinline__ float step_error(uint32_t state, int phase, const EncParams& p,
                                            const float* t, uint32_t* fine_out) {
  if (p.family == 0) {
    const uint32_t r1 = state * kSyAv[phase];
    const uint32_t r = (r1 & 0x87878787u) * 0x11u + r1;
    const float d0 = half_byte(r, 0) - t[0];
    const float d1 = half_byte(r, 1) - t[1];
    const float d2 = half_byte(r, 2) - t[2];
    const float d3 = half_byte(r, 3) - t[3];
    return fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
  }
  const uint32_t c = coarse_word(state, phase, p.family);
  const float fmax = static_cast<float>((1 << p.f_bits) - 1);
  const float half_delta = 0.5f * static_cast<float>(p.delta);
  const float inv_half_delta = 1.f / half_delta;
  const float half_sc = 0.5f * static_cast<float>(p.sc);
  float err = 0.f;
  uint32_t fine = 0;
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    // base = 128 + sc*c_v/2 in the mapped domain.
    const float base = fmaf(half_sc, static_cast<float>((c >> (8 * v)) & 255u), 128.f);
    float f = rintf((t[v] - base) * inv_half_delta);
    f = fminf(fmaxf(f, 0.f), fmax);
    const float d = fmaf(half_delta, f, base) - t[v];
    err = fmaf(d, d, err);
    fine |= static_cast<uint32_t>(f) << (8 * v);
  }
  if (fine_out) *fine_out = fine;
  return err;
}

// Bits [first, total) of the trellis stream must equal `prefix` (overlap bits) in pass 2.
__device__ __forceinline__ void step_constraint(int step, const EncParams& p, uint32_t prefix,
                                                uint32_t* cmask, uint32_t* cval) {
  const int total = p.n_steps * p.kS;
  const int overlap = p.L - p.kS;
  const int first = total - overlap;
  const int lo = step * p.kS, hi = (step + 1) * p.kS;
  const int a = lo > first ? lo : first;
  const int b = hi < total ? hi : total;
  if (a >= b) {
    *cmask = 0u;
    *cval = 0u;
    return;
  }
  const int width = b - a;
  const int shift_in_step = hi - b;
  const uint32_t wmask = (width >= 32) ? 0xFFFFFFFFu : ((1u << width) - 1u);
  *cmask = wmask << shift_in_step;
  *cval = ((prefix >> (total - b)) & wmask) << shift_in_step;
}

__device__ void bitonic_sort(float* key, uint32_t* val, int n) {
  for (int size = 2; size <= n; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = threadIdx.x; i < (n >> 1); i += blockDim.x) {
        const int lo = 2 * i - (i & (stride - 1));
        const int hi = lo + stride;
        const bool ascending = ((lo & size) == 0);
        const float a = key[lo], b = key[hi];
        if ((a > b) == ascending) {
          key[lo] = b;
          key[hi] = a;
          const uint32_t t = val[lo];
          val[lo] = val[hi];
          val[hi] = t;
        }
      }
      __syncthreads();
    }
  }
}

// One beam step: expand survivors, keep the best `keep` candidates.
// Returns the number of live survivors after the step.
template <int FAMILY>
__device__ int beam_step(const EncParams& p, int step, int n_surv, uint32_t* surv_state, float* surv_cost,
                         float* cand_cost, uint32_t* cand_id, const float* targets, bool constrained,
                         uint32_t prefix, uint32_t* bp_out) {
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int nb = 1 << p.kS;
  const uint32_t mask = lmask(p.L);
  const int phase = step & 3;
  uint32_t cmask = 0u, cval = 0u;
  if (constrained) step_constraint(step, p, prefix, &cmask, &cval);
  float t[4];
#pragma unroll
  for (int v = 0; v < 4; ++v) t[v] = targets[4 * step + v];

  for (int i = threadIdx.x; i < p.n_cand; i += blockDim.x) {
    cand_cost[i] = INFINITY;
    cand_id[i] = 0xFFFFFFFFu;
  }
  __syncthreads();

  const int n_warps = static_cast<int>(blockDim.x) / kWarp;
  for (int s = warp; s < n_surv; s += n_warps) {
    const uint32_t base_state = surv_state[s];
    const float base_cost = surv_cost[s];
    float best[kPerLane];
    uint32_t bid[kPerLane];
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      best[k] = INFINITY;
      bid[k] = 0u;
    }
    auto consider = [&](float e, uint32_t b) {
      if (e < best[kPerLane - 1]) {
        // Register-resident insertion: compile-time indices only.
        float ce = e;
        uint32_t cb = b;
#pragma unroll
        for (int k = 0; k < kPerLane; ++k) {
          if (ce < best[k]) {
            const float tf = best[k];
            best[k] = ce;
            ce = tf;
            const uint32_t tb = bid[k];
            bid[k] = cb;
            cb = tb;
          }
        }
      }
    };
    const uint32_t x0 = (base_state << p.kS) & mask;
    if (cmask != 0u) {
      // Constrained tail-biting steps: few legal branches, generic path.
      for (int b = lane; b < nb; b += kWarp) {
        if ((static_cast<uint32_t>(b) & cmask) != cval) continue;
        consider(step_error(x0 | static_cast<uint32_t>(b), phase, p, t, nullptr), static_cast<uint32_t>(b));
      }
    } else if (FAMILY == 0) {
      // x*K is linear in b: advance the product instead of multiplying per branch.
      const uint32_t k = kSyAv[phase];
      uint32_t r1 = (x0 + static_cast<uint32_t>(lane)) * k;
      const uint32_t dk = k * static_cast<uint32_t>(kWarp);
#pragma unroll 4
      for (int b = lane; b < nb; b += kWarp, r1 += dk) {
        const uint32_t r = (r1 & 0x87878787u) * 0x11u + r1;
        const float d0 = half_byte(r, 0) - t[0];
        const float d1 = half_byte(r, 1) - t[1];
        const float d2 = half_byte(r, 2) - t[2];
        const float d3 = half_byte(r, 3) - t[3];
        consider(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3))), static_cast<uint32_t>(b));
      }
    } else {
      const uint32_t k0 = kK0[phase], k1 = kK1[phase];
      uint32_t a = (x0 + static_cast<uint32_t>(lane)) * k0;
      uint32_t bb = (x0 + static_cast<uint32_t>(lane)) * k1;
      const uint32_t da = k0 * static_cast<uint32_t>(kWarp), db = k1 * static_cast<uint32_t>(kWarp);
      const float fmax = static_cast<float>((1 << p.f_bits) - 1);
      const float half_delta = 0.5f * static_cast<float>(p.delta);
      const float inv_half_delta = 1.f / half_delta;
      const float half_sc = 0.5f * static_cast<float>(p.sc);
#pragma unroll 2
      for (int b = lane; b < nb; b += kWarp, a += da, bb += db) {
        uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        if (FAMILY == 2) c += bb & 0x0F0F0F0Fu;
        float err = 0.f;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const float base = fmaf(half_sc, static_cast<float>((c >> (8 * v)) & 255u), 128.f);
          float f = rintf((t[v] - base) * inv_half_delta);
          f = fminf(fmaxf(f, 0.f), fmax);
          const float d = fmaf(half_delta, f, base) - t[v];
          err = fmaf(d, d, err);
        }
        consider(err, static_cast<uint32_t>(b));
      }
    }
    // Warp-wide extraction of the survivor's best `per_parent` branches.
    for (int r = 0; r < p.per_parent; ++r) {
      float v = best[0];
      int who = lane;
#pragma unroll
      for (int off = kWarp / 2; off > 0; off >>= 1) {
        const float ov = shfl_xor_f(v, off);
        const int ow = shfl_xor_i(who, off);
        if (ov < v || (ov == v && ow < who)) {
          v = ov;
          who = ow;
        }
      }
      if (!(v < INFINITY)) break;
      if (lane == who) {
        cand_cost[s * p.per_parent + r] = base_cost + v;
        cand_id[s * p.per_parent + r] = (static_cast<uint32_t>(s) << p.kS) | bid[0];
#pragma unroll
        for (int k = 0; k < kPerLane - 1; ++k) {
          best[k] = best[k + 1];
          bid[k] = bid[k + 1];
        }
        best[kPerLane - 1] = INFINITY;
      }
    }
  }
  __syncthreads();
  bitonic_sort(cand_cost, cand_id, p.n_cand);

  // New survivors are the first `keep` finite candidates (already ascending).
  __shared__ int live;
  if (threadIdx.x == 0) live = 0;
  __syncthreads();
  // Stage new states in registers before overwriting the survivor arrays.
  const int width = p.keep;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    if (cand_cost[j] < INFINITY) atomicMax(&live, j + 1);
  }
  __syncthreads();
  const int n_new = live;
  // Each thread handles up to keep/blockDim survivors; keep <= 2048 -> <= 8 per thread.
  uint32_t ns_buf[8];
  float nc_buf[8];
  int cnt = 0;
  for (int j = threadIdx.x; j < n_new; j += blockDim.x) {
    const uint32_t id = cand_id[j];
    const uint32_t parent = id >> p.kS;
    const uint32_t b = id & static_cast<uint32_t>(nb - 1);
    ns_buf[cnt] = ((surv_state[parent] << p.kS) | b) & mask;
    nc_buf[cnt] = cand_cost[j];
    if (bp_out) bp_out[j] = id;
    ++cnt;
  }
  __syncthreads();
  cnt = 0;
  for (int j = threadIdx.x; j < n_new; j += blockDim.x) {
    surv_state[j] = ns_buf[cnt];
    surv_cost[j] = nc_buf[cnt];
    ++cnt;
  }
  __syncthreads();
  return n_new;
}

template <int THREADS, int FAMILY>
__global__ __launch_bounds__(THREADS) void cutlass_fitq_encode_kernel(const float* __restrict__ targets, int32_t* __restrict__ words_out,
                                   uint8_t* __restrict__ q_out, uint32_t* __restrict__ backptr,
                                   EncParams p) {
  extern __shared__ unsigned char smem[];
  uint32_t* surv_state = reinterpret_cast<uint32_t*>(smem);
  float* surv_cost = reinterpret_cast<float*>(surv_state + p.keep);
  float* cand_cost = surv_cost + p.keep;
  uint32_t* cand_id = reinterpret_cast<uint32_t*>(cand_cost + p.n_cand);
  float* tgt = reinterpret_cast<float*>(cand_id + p.n_cand);
  __shared__ uint32_t chosen[kMaxSteps];
  __shared__ uint32_t prefix_sh;

  const int ring = blockIdx.x;
  const int n_values = p.n_steps * 4;
  for (int i = threadIdx.x; i < n_values; i += blockDim.x) tgt[i] = fmaf(0.5f, targets[static_cast<size_t>(ring) * n_values + i], 128.f);
  uint32_t* bp = backptr + static_cast<size_t>(ring) * p.n_steps * p.keep;
  const int overlap = p.L - p.kS;
  const uint32_t omask = (overlap >= 32) ? 0xFFFFFFFFu : ((1u << overlap) - 1u);

  // Pass 1: warm up on the last `warmup` steps from state 0, then the whole ring.
  if (threadIdx.x == 0) {
    surv_state[0] = 0u;
    surv_cost[0] = 0.f;
  }
  __syncthreads();
  int n_surv = 1;
  const int total1 = p.warmup + p.n_steps;
  for (int it = 0; it < total1; ++it) {
    const int step = it < p.warmup ? (p.n_steps - p.warmup + it) : (it - p.warmup);
    if (it == p.warmup) {
      // Restart costs at the ring start so the warm-up does not bias selection.
      for (int j = threadIdx.x; j < n_surv; j += blockDim.x) surv_cost[j] = 0.f;
      __syncthreads();
    }
    n_surv = beam_step<FAMILY>(p, step, n_surv, surv_state, surv_cost, cand_cost, cand_id, tgt, false, 0u, nullptr);
  }
  if (threadIdx.x == 0) prefix_sh = surv_state[0] & omask;
  __syncthreads();
  const uint32_t prefix = prefix_sh;

  // Pass 2: start from the prefix and force the ring's last bits back to it.
  if (threadIdx.x == 0) {
    surv_state[0] = prefix;
    surv_cost[0] = 0.f;
  }
  __syncthreads();
  n_surv = 1;
  for (int step = 0; step < p.n_steps; ++step) {
    n_surv = beam_step<FAMILY>(p, step, n_surv, surv_state, surv_cost, cand_cost, cand_id, tgt, true, prefix,
                       bp + static_cast<size_t>(step) * p.keep);
  }

  if (threadIdx.x == 0) {
    // Backtrack from the best survivor (index 0 after the sort).
    uint32_t slot = 0u;
    for (int step = p.n_steps - 1; step >= 0; --step) {
      const uint32_t id = bp[static_cast<size_t>(step) * p.keep + slot];
      chosen[step] = id & ((1u << p.kS) - 1u);
      slot = id >> p.kS;
    }
    // Trellis stream words, MSB-first.
    int32_t* w = words_out + static_cast<size_t>(ring) * p.words_total;
    for (int i = 0; i < p.words_coarse; ++i) w[i] = 0;
    uint32_t acc = 0u;
    int acc_bits = 0, wi = 0;
    for (int step = 0; step < p.n_steps; ++step) {
      for (int j = p.kS - 1; j >= 0; --j) {
        acc = (acc << 1) | ((chosen[step] >> j) & 1u);
        if (++acc_bits == 32) {
          w[wi++] = static_cast<int32_t>(acc);
          acc = 0u;
          acc_bits = 0;
        }
      }
    }
    if (acc_bits) w[wi++] = static_cast<int32_t>(acc << (32 - acc_bits));
    // Replay the states: q values and fine bits.
    const uint32_t mask = lmask(p.L);
    uint32_t state = prefix;
    uint32_t fine_steps[kMaxSteps];
    uint8_t* q = q_out + static_cast<size_t>(ring) * n_values;
    for (int step = 0; step < p.n_steps; ++step) {
      state = ((state << p.kS) | chosen[step]) & mask;
      const int phase = step & 3;
      uint32_t r;
      if (p.family == 0) {
        const uint32_t r1 = state * kSyAv[phase];
        r = (r1 & 0x87878787u) * 0x11u + r1;
        fine_steps[step] = 0u;
      } else {
        uint32_t fine = 0u;
        step_error(state, phase, p, tgt + 4 * step, &fine);
        const uint32_t c = coarse_word(state, phase, p.family);
        r = static_cast<uint32_t>(p.sc) * c + static_cast<uint32_t>(p.delta) * fine;
        fine_steps[step] = fine;
      }
      for (int v = 0; v < 4; ++v) q[4 * step + v] = static_cast<uint8_t>((r >> (8 * v)) & 255u);
    }
    if (p.family != 0) {
      int32_t* wf = w + p.words_coarse;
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
          const uint32_t* s = fine_steps + 8 * g;
          const uint32_t u0 = s[0] | (s[1] << 3) | ((s[6] & 0x03030303u) << 6);
          const uint32_t u1 = s[2] | (s[3] << 3) | ((s[6] & 0x04040404u) << 4) | ((s[7] & 0x01010101u) << 7);
          const uint32_t u2 = s[4] | (s[5] << 3) | ((s[7] & 0x06060606u) << 5);
          wf[3 * g] = static_cast<int32_t>(u0);
          wf[3 * g + 1] = static_cast<int32_t>(u1);
          wf[3 * g + 2] = static_cast<int32_t>(u2);
        }
      }
    }
  }
}

int next_pow2(int v) {
  int p = 1;
  while (p < v) p <<= 1;
  return p;
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> fitq_encode(const at::Tensor& targets, int64_t L, int64_t kS, int64_t family,
                                               int64_t sc, int64_t delta, int64_t f_bits, int64_t keep,
                                               int64_t per_parent, int64_t warmup) {
  TORCH_CHECK(targets.is_cuda() && targets.is_contiguous() && targets.scalar_type() == at::kFloat &&
                  targets.dim() == 2,
              "FITQ encode: targets must be a contiguous CUDA float32 [rings, values] tensor");
  const int64_t n_values = targets.size(1);
  TORCH_CHECK(n_values > 0 && n_values % 32 == 0 && n_values <= kRingValues,
              "FITQ encode: rings hold 32*m <= 256 values");
  TORCH_CHECK(L >= 8 && L <= 32 && kS >= 1 && kS <= 12 && kS < L, "FITQ encode: invalid L/kS");
  TORCH_CHECK(family >= 0 && family <= 2, "FITQ encode: invalid code family");
  TORCH_CHECK(family == 0 || (f_bits >= 2 && f_bits <= 4 && delta > 0 && sc > 0),
              "FITQ encode: invalid split-trellis constants");
  TORCH_CHECK(keep >= 1 && keep <= 2048, "FITQ encode: keep must be in [1, 2048]");
  TORCH_CHECK(per_parent >= 1 && per_parent <= 32, "FITQ encode: per_parent must be in [1, 32]");
  const int n_steps = static_cast<int>(n_values / 4);
  TORCH_CHECK(warmup >= 0 && warmup <= n_steps, "FITQ encode: warmup exceeds the ring");
  const int64_t rings = targets.size(0);

  EncParams p{};
  p.L = static_cast<int>(L);
  p.kS = static_cast<int>(kS);
  p.family = static_cast<int>(family);
  p.sc = static_cast<int>(sc);
  p.delta = static_cast<int>(delta);
  p.f_bits = static_cast<int>(f_bits);
  p.keep = static_cast<int>(keep);
  const int nb = 1 << p.kS;
  p.per_parent = static_cast<int>(std::min<int64_t>(per_parent, std::min(nb, kWarp * kPerLane)));
  p.n_cand = next_pow2(p.keep * p.per_parent);
  TORCH_CHECK(p.n_cand <= 8192, "FITQ encode: keep * per_parent exceeds 8192 candidates");
  p.n_steps = n_steps;
  p.warmup = static_cast<int>(warmup);
  p.words_coarse = static_cast<int>((n_steps * p.kS + 31) / 32);
  const int fine_words = family == 0 ? 0 : (n_steps * 4 * p.f_bits) / 32;
  p.words_total = p.words_coarse + fine_words;

  auto words = at::empty({rings, p.words_total}, targets.options().dtype(at::kInt));
  auto q = at::empty({rings, n_values}, targets.options().dtype(at::kByte));
  if (rings == 0) return {words, q};
  const int64_t backptr_bytes_per_ring = int64_t(n_steps) * p.keep * sizeof(uint32_t);
  const int64_t ring_chunk = std::max<int64_t>(
      1, std::min<int64_t>(rings, kBackptrBudgetBytes / backptr_bytes_per_ring));
  auto backptr = at::empty({ring_chunk * n_steps * p.keep}, targets.options().dtype(at::kInt));

  const size_t smem = static_cast<size_t>(p.keep) * 8 + static_cast<size_t>(p.n_cand) * 8 + n_values * 4;
  const at::cuda::CUDAGuard guard(targets.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  // Few rings (an LDLQ block column of a narrow matrix) leave most SMs idle;
  // give each ring 4x the warps so its survivors expand in parallel.
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, targets.get_device()));
  const bool wide = rings < static_cast<int64_t>(2 * sms);
  auto launch = [&](auto kernel, int threads) {
    if (smem > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(smem)));
    }
    const float* target_ptr = targets.data_ptr<float>();
    int32_t* word_ptr = words.data_ptr<int32_t>();
    uint8_t* q_ptr = q.data_ptr<uint8_t>();
    auto* back_ptr = reinterpret_cast<uint32_t*>(backptr.data_ptr<int32_t>());
    for (int64_t start = 0; start < rings; start += ring_chunk) {
      const int64_t count = std::min<int64_t>(ring_chunk, rings - start);
      kernel<<<static_cast<unsigned>(count), threads, smem, stream>>>(
          target_ptr + start * n_values, word_ptr + start * p.words_total,
          q_ptr + start * n_values, back_ptr, p);
    }
  };
  switch ((wide ? 3 : 0) + p.family) {
    case 0: launch(cutlass_fitq_encode_kernel<kThreads, 0>, kThreads); break;
    case 1: launch(cutlass_fitq_encode_kernel<kThreads, 1>, kThreads); break;
    case 2: launch(cutlass_fitq_encode_kernel<kThreads, 2>, kThreads); break;
    case 3: launch(cutlass_fitq_encode_kernel<1024, 0>, 1024); break;
    case 4: launch(cutlass_fitq_encode_kernel<1024, 1>, 1024); break;
    default: launch(cutlass_fitq_encode_kernel<1024, 2>, 1024); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {words, q};
}
