// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// CPTC tail-biting Viterbi encoder for CPUs. Same algorithm and outputs as the
// CUDA/HIP kernel in gptqmodel_ext/cptc/cptc_kernels.cu and the FP32 Torch
// reference in gptqmodel/quantization/cptc.py:
//
//   * Each block runs two passes. Pass 1 searches the half-rotated block and
//     backtraces from the best terminal prefix to the seam. Pass 2 pins that
//     seam, searches the unrotated block and backtraces the full path.
//   * A prefix cost is the minimum over the 2**bits branches that share it.
//     Branches are evaluated in increasing order and ties keep the lowest
//     branch id, matching the Torch reduction.
//
// Blocks are independent, so rows run in parallel through at::parallel_for.
// The branch loop is compiled three times (scalar, AVX2, AVX-512) and picked at
// run time. Every path uses the same FP32 operation order and the build
// disables FP contraction, so the discrete paths are bit-identical to Torch.

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define CPTC_CPU_X86 1
#else
#define CPTC_CPU_X86 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define CPTC_CPU_NEON 1
#else
#define CPTC_CPU_NEON 0
#endif

namespace cptc_cpu {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

template <int Bits>
inline void step_scalar(const float* decoded, const float* prev, float* curr, uint8_t* back,
                        float target, int prefixes, int mask, bool use_prev, bool store, int pinned) {
  constexpr int choices = 1 << Bits;
  for (int p = 0; p < prefixes; ++p) {
    const int base = p * choices;
    float best = kInf;
    int selected = 0;
    if (pinned >= 0) {
      for (int u = 0; u < choices; ++u) {
        const int state = base + u;
        if ((state & mask) != pinned) {
          continue;
        }
        const float diff = target - decoded[state];
        const float score = diff * diff;
        if (score < best) {
          best = score;
          selected = u;
        }
      }
    } else if (use_prev) {
      for (int u = 0; u < choices; ++u) {
        const int state = base + u;
        const float diff = target - decoded[state];
        const float score = diff * diff + prev[state & mask];
        if (score < best) {
          best = score;
          selected = u;
        }
      }
    } else {
      for (int u = 0; u < choices; ++u) {
        const float diff = target - decoded[base + u];
        const float score = diff * diff;
        if (score < best) {
          best = score;
          selected = u;
        }
      }
    }
    curr[p] = best;
    if (store) {
      back[p] = static_cast<uint8_t>(selected);
    }
  }
}

#define CPTC_ISA 0
#define CPTC_NS isa_scalar
#define CPTC_TARGET
#include "cptc_cpu_viterbi.h"
#undef CPTC_TARGET
#undef CPTC_NS
#undef CPTC_ISA

#if CPTC_CPU_X86
#define CPTC_ISA 1
#define CPTC_NS isa_avx2
#define CPTC_TARGET __attribute__((target("avx2")))
#include "cptc_cpu_viterbi.h"
#undef CPTC_TARGET
#undef CPTC_NS
#undef CPTC_ISA

#define CPTC_ISA 2
#define CPTC_NS isa_avx512
#define CPTC_TARGET __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#include "cptc_cpu_viterbi.h"
#undef CPTC_TARGET
#undef CPTC_NS
#undef CPTC_ISA
#endif

#if CPTC_CPU_NEON
#define CPTC_ISA 3
#define CPTC_NS isa_neon
#define CPTC_TARGET
#include "cptc_cpu_viterbi.h"
#undef CPTC_TARGET
#undef CPTC_NS
#undef CPTC_ISA
#endif

using StepFn = void (*)(const float*, const float*, float*, uint8_t*, float, int, int, bool, bool, int);
using RowFn = void (*)(const float*, const float*, int32_t*, uint8_t*, float*, int, int, StepFn);

template <int Bits>
void encode_row(const float* input, const float* decoded, int32_t* path, uint8_t* back, float* costs,
                int length, int prefixes, StepFn step) {
  const int mask = prefixes - 1;
  int overlap = 0;
  for (int pass = 0; pass < 2; ++pass) {
    const int first = pass == 0 ? length / 2 : 0;
    for (int t = 0; t < length; ++t) {
      const float target = input[t ^ first];
      const float* prev = costs + ((t + 1) & 1) * prefixes;
      float* curr = costs + (t & 1) * prefixes;
      const int pinned = (pass == 1 && t == 0) ? overlap : -1;
      step(decoded, prev, curr, back + static_cast<int64_t>(t) * prefixes, target, prefixes, mask,
           t != 0, t >= first, pinned);
    }
    if (pass == 0) {
      const float* final = costs + ((length - 1) & 1) * prefixes;
      float best = kInf;
      int index = 0;
      for (int p = 0; p < prefixes; ++p) {
        if (final[p] < best) {
          best = final[p];
          index = p;
        }
      }
      int prefix = index;
      for (int t = length - 1; t >= first; --t) {
        const int state = (prefix << Bits) | back[static_cast<int64_t>(t) * prefixes + prefix];
        prefix = state & mask;
      }
      overlap = prefix;
    } else {
      int prefix = overlap;
      for (int t = length - 1; t >= first; --t) {
        const int state = (prefix << Bits) | back[static_cast<int64_t>(t) * prefixes + prefix];
        prefix = state & mask;
        path[t] = state;
      }
    }
  }
}

RowFn row_fn(int bits) {
  switch (bits) {
    case 1: return encode_row<1>;
    case 2: return encode_row<2>;
    case 3: return encode_row<3>;
    case 4: return encode_row<4>;
    case 5: return encode_row<5>;
    default: return encode_row<6>;
  }
}

int best_isa() {
#if CPTC_CPU_X86
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl")) {
    return 2;
  }
  if (__builtin_cpu_supports("avx2")) {
    return 1;
  }
#endif
#if CPTC_CPU_NEON
  return 3;
#endif
  return 0;
}

int resolve_isa(int64_t requested) {
  const int best = best_isa();
  if (requested < 0 || requested > best) {
    return best;
  }
  return static_cast<int>(requested);
}

template <int Bits>
StepFn step_fn(int isa) {
#if CPTC_CPU_X86
  if (isa == 2) {
    return isa_avx512::step<Bits>;
  }
  if (isa == 1) {
    return isa_avx2::step<Bits>;
  }
#endif
#if CPTC_CPU_NEON
  if (isa == 3) {
    return isa_neon::step<Bits>;
  }
#endif
  return isa_scalar::step<Bits>;
}

StepFn select_step(int bits, int isa) {
  switch (bits) {
    case 1: return step_fn<1>(isa);
    case 2: return step_fn<2>(isa);
    case 3: return step_fn<3>(isa);
    case 4: return step_fn<4>(isa);
    case 5: return step_fn<5>(isa);
    default: return step_fn<6>(isa);
  }
}

}  // namespace

int64_t isa() { return best_isa(); }

at::Tensor encode(const at::Tensor& blocks, const at::Tensor& decoded, int64_t bits, int64_t isa) {
  TORCH_CHECK(blocks.is_cpu() && blocks.is_contiguous() && blocks.scalar_type() == at::kFloat,
              "CPTC CPU: blocks must be a contiguous CPU float tensor");
  TORCH_CHECK(decoded.is_cpu() && decoded.is_contiguous() && decoded.scalar_type() == at::kFloat,
              "CPTC CPU: decoded states must be a contiguous CPU float tensor");
  TORCH_CHECK(bits >= 1 && bits <= 6, "CPTC CPU: bits must be in [1, 6]");
  TORCH_CHECK(blocks.dim() == 2, "CPTC CPU: blocks must be 2-D");
  const int64_t rows = blocks.size(0);
  const int length = static_cast<int>(blocks.size(1));
  TORCH_CHECK(length == 128 || length == 256, "CPTC CPU: block length must be 128 or 256");
  const int64_t states = decoded.numel();
  TORCH_CHECK(states >= (1 << bits) && states <= 65536 && (states & (states - 1)) == 0,
              "CPTC CPU: decoded states must be a power of two in [2**bits, 65536]");
  const int prefixes = static_cast<int>(states >> bits);
  auto path = at::empty(blocks.sizes(), blocks.options().dtype(at::kInt));
  if (rows == 0) {
    return path;
  }
  constexpr int64_t kScratchBudgetBytes = 256LL << 20;
  const int64_t scratch_per_row =
      int64_t(length) * prefixes + 2 * int64_t(prefixes) * sizeof(float);
  const int64_t row_chunk = std::min<int64_t>(
      rows, std::max<int64_t>(1, kScratchBudgetBytes / std::max<int64_t>(1, scratch_per_row)));
  auto back = at::empty({row_chunk, length, prefixes}, blocks.options().dtype(at::kByte));
  auto costs = at::empty({row_chunk, 2, prefixes}, blocks.options());
  const float* input = blocks.const_data_ptr<float>();
  const float* codebook = decoded.const_data_ptr<float>();
  int32_t* out = path.data_ptr<int32_t>();
  uint8_t* back_ptr = back.data_ptr<uint8_t>();
  float* cost_ptr = costs.data_ptr<float>();
  const RowFn fn = row_fn(static_cast<int>(bits));
  const StepFn step = select_step(static_cast<int>(bits), resolve_isa(isa));
  const int64_t threads = std::max<int64_t>(1, at::get_num_threads());
  for (int64_t start = 0; start < rows; start += row_chunk) {
    const int64_t count = std::min<int64_t>(row_chunk, rows - start);
    const int64_t grain = std::max<int64_t>(1, count / (threads * 8));
    at::parallel_for(0, count, grain, [&](int64_t begin, int64_t end) {
      for (int64_t offset = begin; offset < end; ++offset) {
        const int64_t row = start + offset;
        fn(input + row * length, codebook, out + row * length,
           back_ptr + offset * length * prefixes, cost_ptr + offset * 2 * prefixes, length, prefixes, step);
      }
    });
  }
  return path;
}

}  // namespace cptc_cpu
