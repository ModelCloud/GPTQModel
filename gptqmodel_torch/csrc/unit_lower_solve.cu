// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Unit lower-triangular solve for the chunked gated delta rule, compiled for
// CUDA (sm_89 and newer) and ROCm (gfx12) instead of running through Triton.
//
// The three entry points compute the same values as
// ``torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)``
// and its gradients:
//
//   * ``uls_forward``   : X = L^-1 B          (forward substitution)
//   * ``uls_backsolve`` : dB = L^-T dX       (back substitution)
//   * ``uls_dl``        : dL = -strict_lower(dB @ X^T)
//
// Only the strict lower triangle of ``system`` is read; the diagonal is one.
//
// Design notes:
//   * One lane owns one right-hand-side column and keeps that whole column of
//     the solution in registers. The triangular sweep is fully unrolled at
//     compile time, so a step needs no shared-memory round trip and L is the
//     only shared operand. That is what makes the kernel faster than the
//     library trsm for these small batched systems, which are otherwise
//     latency-bound.
//   * ``spb`` systems share a block so that a narrow right-hand side still
//     fills the block. Shared memory per block stays under 48 KiB, so the
//     kernel never needs an opt-in dynamic shared-memory carveout.
//   * The wavefront width is read at runtime (32 on NVIDIA, 64 on ROCm) so one
//     source compiles and performs on both. All arithmetic is FP32 FMA, so
//     rounding follows a substitution rather than a tensor-core inverse.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <limits>
#include <vector>

namespace {

// Largest dynamic shared-memory request we make. Staying at or below the 48 KiB
// default keeps the launch valid without a per-architecture attribute call.
constexpr int kSharedBudget = 48 * 1024;

template <int C>
__global__ void cutlass_uls_forward_kernel(const float* __restrict__ L,
                                   const float* __restrict__ B,
                                   float* __restrict__ X, long systems, int D, int stride,
                                   int wave, int wps, int spb) {
  extern __shared__ float smem[];
  const int per_system = wps * wave;
  const int local = threadIdx.x % per_system;
  const int slot = static_cast<int>(threadIdx.x / per_system);
  const bool valid = static_cast<long>(blockIdx.x) * spb + slot < systems;
  // Out-of-range slots recompute the last system instead of returning, because
  // a divergent return would skip the block-wide barrier below.
  const int sys = valid ? static_cast<int>(blockIdx.x) * spb + slot : static_cast<int>(systems) - 1;
  const int lane = local % wave;
  const int col = (local / wave) * wave + lane;
  const bool active = col < D;

  float* sL = smem + static_cast<long>(slot) * C * C;
  const float* Ln = L + static_cast<long>(sys) * C * C;
  const float* Bn = B + static_cast<long>(sys) * C * stride;
  float* Xn = X + static_cast<long>(sys) * C * stride;

  for (int idx = local; idx < C * C / 4; idx += per_system)
    reinterpret_cast<float4*>(sL)[idx] = reinterpret_cast<const float4*>(Ln)[idx];
  __syncthreads();

  float x[C];
#pragma unroll
  for (int i = 0; i < C; ++i) x[i] = active ? Bn[i * stride + col] : 0.f;
#pragma unroll
  for (int i = 1; i < C; ++i) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int j = 0;
#pragma unroll
    for (; j + 4 <= i; j += 4) {
      const float4 l = *reinterpret_cast<const float4*>(sL + i * C + j);
      a0 += l.x * x[j + 0];
      a1 += l.y * x[j + 1];
      a2 += l.z * x[j + 2];
      a3 += l.w * x[j + 3];
    }
#pragma unroll
    for (; j < i; ++j) a0 += sL[i * C + j] * x[j];
    x[i] -= (a0 + a1) + (a2 + a3);
  }
  if (valid && active)
#pragma unroll
    for (int i = 0; i < C; ++i) Xn[i * stride + col] = x[i];
}

template <int C>
__global__ void cutlass_uls_backsolve_kernel(const float* __restrict__ L,
                                     const float* __restrict__ G,
                                     float* __restrict__ GB, long systems, int D, int stride,
                                     int wave, int wps, int spb) {
  extern __shared__ float smem[];
  const int per_system = wps * wave;
  const int local = threadIdx.x % per_system;
  const int slot = static_cast<int>(threadIdx.x / per_system);
  const bool valid = static_cast<long>(blockIdx.x) * spb + slot < systems;
  const int sys = valid ? static_cast<int>(blockIdx.x) * spb + slot : static_cast<int>(systems) - 1;
  const int lane = local % wave;
  const int col = (local / wave) * wave + lane;
  const bool active = col < D;

  float* sL = smem + static_cast<long>(slot) * C * C;
  const float* Ln = L + static_cast<long>(sys) * C * C;
  const float* Gn = G + static_cast<long>(sys) * C * stride;
  float* GBn = GB + static_cast<long>(sys)
               * C * stride;

  for (int idx = local; idx < C * C / 4; idx += per_system)
    reinterpret_cast<float4*>(sL)[idx] = reinterpret_cast<const float4*>(Ln)[idx];
  __syncthreads();

  float g[C];
#pragma unroll
  for (int i = 0; i < C; ++i) g[i] = active ? Gn[i * stride + col] : 0.f;
#pragma unroll
  for (int i = C - 1; i >= 1; --i) {
    const float gi = g[i];
    int j = 0;
#pragma unroll
    for (; j + 4 <= i; j += 4) {
      const float4 l = *reinterpret_cast<const float4*>(sL + i * C + j);
      g[j + 0] -= l.x * gi;
      g[j + 1] -= l.y * gi;
      g[j + 2] -= l.z * gi;
      g[j + 3] -= l.w * gi;
    }
#pragma unroll
    for (; j < i; ++j) g[j] -= sL[i * C + j] * gi;
  }
  if (valid && active)
#pragma unroll
    for (int i = 0LL; i < C; ++i)
      GBn[i * stride + col] = g[i];
}

// dL = -strict_lower(dB @ X^T). 8x8 threads always cover the C x C output, so
// each thread owns a (C / 8) x (C / 8) register tile and reads shared as float4.
template <int C, int TS>
__global__ void cutlass_uls_dl_kernel(const float* __restrict__ GB,
                              const float* __restrict__ X,
                              float* __restrict__ GL, long systems, int D, int spb) {
  extern __shared__ float smem[];
  const int S = 36;  // one 32-wide d tile, float4 padded
  const int slot = static_cast<int>(threadIdx.x) >> 6;
  const bool valid = static_cast<long>(blockIdx.x) * spb + slot < systems;
  const long n = valid ? static_cast<long>(blockIdx.x) * spb + slot : systems - 1;
  float* sg = smem + static_cast<long>(slot) * 2 * C * S;
  float* sx = sg + C * S;
  const float* GBn = GB + n * C * D;
  const float* Xn = X + n * C * D;
  float* GLn = GL + n * C * C;
  const int tx = threadIdx.x & 7;
  const int ty = (threadIdx.x >> 3) & 7;
  const int r0 = ty * TS;
  const int c0 = tx * TS;

  float acc[TS][TS];
#pragma unroll
  for (int a = 0; a < TS; ++a)
#pragma unroll
    for (int b = 0; b < TS; ++b) acc[a][b] = 0.f;

  // A row starts at r * D floats, so a 16-byte vector load is aligned only
  // when the right-hand-side width is a multiple of four. Otherwise the
  // scalar tail path handles every row.
  const bool vector_ok = (D & 3) == 0;
  for (int d0 = 0; d0 < D; d0 += 32) {
    for (int idx = threadIdx.x & 63; idx < C * 8; idx += 64) {
      const int r = idx >> 3;
      const int dq = (idx & 7) * 4;
      float g4[4] = {0.f, 0.f, 0.f, 0.f};
      float x4[4] = {0.f, 0.f, 0.f, 0.f};
      if (vector_ok && d0 + dq + 3 < D) {
        *reinterpret_cast<float4*>(g4) = *reinterpret_cast<const float4*>(GBn + r * D + d0 + dq);
        *reinterpret_cast<float4*>(x4) = *reinterpret_cast<const float4*>(Xn + r * D + d0 + dq);
      } else {
        for (int t = 0; t < 4; ++t) {
          const int d = d0 + dq + t;
          if (d < D) {
            g4[t] = GBn[r * D + d];
            x4[t] = Xn[r * D + d];
          }
        }
      }
      *reinterpret_cast<float4*>(sg + r * S + dq) = *reinterpret_cast<const float4*>(g4);
      *reinterpret_cast<float4*>(sx + r * S + dq) = *reinterpret_cast<const float4*>(x4);
    }
    __syncthreads();
#pragma unroll
    for (int dd = 0; dd < 32; dd += 4) {
      float gr[TS][4], xc[TS][4];
#pragma unroll
      for (int a = 0; a < TS; ++a)
        *reinterpret_cast<float4*>(gr[a]) = *reinterpret_cast<const float4*>(sg + (r0 + a) * S + dd);
#pragma unroll
      for (int b = 0; b < TS; ++b)
        *reinterpret_cast<float4*>(xc[b]) = *reinterpret_cast<const float4*>(sx + (c0 + b) * S + dd);
#pragma unroll
      for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int a = 0; a < TS; ++a)
#pragma unroll
          for (int b = 0; b < TS; ++b) acc[a][b] += gr[a][t] * xc[b][t];
    }
    __syncthreads();
  }

  if (!valid) return;
#pragma unroll
  for (int a = 0; a < TS; ++a)
#pragma unroll
    for (int b = 0; b < TS; ++b) {
      const int r = r0 + a;
      const int c = c0 + b;
      GLn[r * C + c] = (r > c) ? -acc[a][b] : 0.f;
    }
}

// Two systems per block keep a narrow right-hand side from leaving most of the
// block idle; the shared-memory budget caps it for the largest chunk size.
int systems_per_block(int chunk) {
  const int by_shared = kSharedBudget / (chunk * chunk * static_cast<int>(sizeof(float)));
  const int spb = by_shared < 1 ? 1 : by_shared;
  return spb > 2 ? 2 : spb;
}

struct Launch {
  int wave;
  int wps;
  int spb;
  int threads;
  size_t shared;
  int tile;  // rhs columns handled per launch
};

Launch plan(int chunk, int width) {
  Launch l{};
  l.wave = at::cuda::getCurrentDeviceProperties()->warpSize;
  l.wps = (width + l.wave - 1) / l.wave;
  if (l.wps < 1) l.wps = 1;
  if (l.wps > 8) l.wps = 8;
  l.spb = systems_per_block(chunk);
  l.threads = l.wps * l.wave * l.spb;
  l.shared = static_cast<size_t>(l.spb) * chunk * chunk * sizeof(float);
  l.tile = l.wps * l.wave;
  return l;
}

}  // namespace

torch::Tensor uls_forward(torch::Tensor system, torch::Tensor rhs) {
  const c10::cuda::OptionalCUDAGuard guard(system.device());
  const int chunk = static_cast<int>(system.size(-1));
  const int width = static_cast<int>(rhs.size(-1));
  auto out = torch::empty(rhs.sizes(), rhs.options());
  const long systems = system.numel() / (chunk * chunk);
  if (systems == 0 || width == 0) return out;

  const Launch l = plan(chunk, width);
  const long grid = (systems + l.spb - 1) / l.spb;
  auto stream = at::cuda::getCurrentCUDAStream();

#define ULS_FORWARD(CC)                                                                              \
  cutlass_uls_forward_kernel<CC><<<grid, l.threads, l.shared, stream>>>(                                     \
      system.data_ptr<float>(), rhs_ptr, out_ptr, systems, cols, width, l.wave, l.wps, l.spb)
  for (int offset = 0; offset < width; offset += l.tile) {
    const int cols = std::min(l.tile, width - offset);
    const float* rhs_ptr = rhs.data_ptr<float>() + offset;
    float* out_ptr = out.data_ptr<float>() + offset;
    if (chunk == 16) {
      ULS_FORWARD(16);
    } else if (chunk == 32) {
      ULS_FORWARD(32);
    } else if (chunk == 64) {
      ULS_FORWARD(64);
    } else {
      TORCH_CHECK(false, "unit lower solve supports chunk sizes 16, 32 and 64, got ", chunk);
    }
  }
#undef ULS_FORWARD
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor uls_backsolve(torch::Tensor system, torch::Tensor grad) {
  const c10::cuda::OptionalCUDAGuard guard(system.device());
  const int chunk = static_cast<int>(system.size(-1));
  const int width = static_cast<int>(grad.size(-1));
  auto out = torch::empty(grad.sizes(), grad.options());
  const long systems = system.numel() / (chunk * chunk);
  if (systems == 0 || width == 0) return out;

  const Launch l = plan(chunk, width);
  const long grid = (systems + l.spb - 1) / l.spb;
  auto stream = at::cuda::getCurrentCUDAStream();

#define ULS_BACKSOLVE(CC)                                                                            \
  cutlass_uls_backsolve_kernel<CC><<<grid, l.threads, l.shared, stream>>>(                                   \
      system.data_ptr<float>(), grad_ptr, out_ptr, systems, cols, width, l.wave, l.wps, l.spb)
  for (int offset = 0; offset < width; offset += l.tile) {
    const int cols = std::min(l.tile, width - offset);
    const float* grad_ptr = grad.data_ptr<float>() + offset;
    float* out_ptr = out.data_ptr<float>() + offset;
    if (chunk == 16) {
      ULS_BACKSOLVE(16);
    } else if (chunk == 32) {
      ULS_BACKSOLVE(32);
    } else if (chunk == 64) {
      ULS_BACKSOLVE(64);
    } else {
      TORCH_CHECK(false, "unit lower solve supports chunk sizes 16, 32 and 64, got ", chunk);
    }
  }
#undef ULS_BACKSOLVE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor uls_dl(torch::Tensor backsolved, torch::Tensor solution, torch::Tensor system) {
  const c10::cuda::OptionalCUDAGuard guard(system.device());
  const int chunk = static_cast<int>(system.size(-1));
  const int width = static_cast<int>(solution.size(-1));
  const long systems = system.numel() / (chunk * chunk);
  // With no right-hand-side columns every gradient of the system is zero.
  if (width == 0) return torch::zeros(system.sizes(), system.options());
  auto out = torch::empty(system.sizes(), system.options());
  if (systems == 0) return out;

  const int spb = chunk == 64 ? 2 : 4;
  const long grid = (systems + spb - 1) / spb;
  const size_t shared = static_cast<size_t>(spb) * 2 * chunk * 36 * sizeof(float);
  auto stream = at::cuda::getCurrentCUDAStream();

#define ULS_DL(CC)                                                                                   \
  cutlass_uls_dl_kernel<CC, CC / 8><<<grid, 64 * spb, shared, stream>>>(                                     \
      backsolved.data_ptr<float>(), solution.data_ptr<float>(), out.data_ptr<float>(), systems,       \
      width, spb)
  if (chunk == 16) {
    ULS_DL(16);
  } else if (chunk == 32) {
    ULS_DL(32);
  } else if (chunk == 64) {
    ULS_DL(64);
  } else {
    TORCH_CHECK(false, "unit lower solve supports chunk sizes 16, 32 and 64, got ", chunk);
  }
#undef ULS_DL
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


// ---------------------------------------------------------------------------
// General triangular solve for the quantization pipeline
//
// ``X = A^-1 B`` for A lower or upper, unit or non-unit diagonal, in FP32 or
// FP64, for any size ``n <= C`` padded to the instantiated capacity. The
// quantization call sites use tiny systems (16-24 rows) with wide right-hand
// sides, so they are launch-bound, not math-bound; this kernel is therefore
// deliberately not unrolled, which keeps the JIT build fast. The delta-rule
// path above keeps its fully unrolled kernels.
//
// FP64 matters here: CPTC YAQA solves its Cholesky blocks in FP64 on purpose,
// and NF57 stores FP64 losslessly, so the accuracy-critical path must not be
// narrowed to FP32 to use a fast kernel.
//
// One lane owns one rhs column and keeps that column of the solution in shared
// memory, so the sweep needs no block sync. ``blockIdx.x`` selects the system
// and ``blockIdx.y`` a right-hand-side column tile, so one system with a wide
// right-hand side still fills the device.
template <int C, typename T>
__device__ __noinline__ void uls_triangular_exceptional_sweep(
    const T* matrix, const T* reciprocals, T* column, int rhs_pitch, bool upper) {
  constexpr int factor_pitch = C + 1;
  for (int step = 0; step < C; ++step) {
    const int row = upper ? C - 1 - step : step;
    const T* coefficients = matrix + row * factor_pitch;
    T sum = T(0);
    for (int index = 0; index < step; ++index) {
      const int pivot = upper ? C - 1 - index : index;
      sum = fma(coefficients[pivot], column[pivot * rhs_pitch], sum);
    }
    const T residual = column[row * rhs_pitch] - sum;
    const T inverse = reciprocals[row];
    column[row * rhs_pitch] = inverse != T(0) ? residual * inverse : residual / coefficients[row];
  }
}

template <typename T, int C>
__global__ void cutlass_uls_triangular_kernel(const T* __restrict__ A,
                                      const T* __restrict__ B,
                                      T* __restrict__ X, int n, int stride,
                                      int wave, int wps, int upper, int unit_diagonal) {
  // A distinct, type-erased declaration: an ``extern __shared__`` name may only
  // carry one type in a translation unit, and the delta-rule kernels above own
  // ``smem`` as float.
  extern __shared__ __align__(16) unsigned char uls_tri_smem[];
  __shared__ int exceptional_reciprocal;
  if (threadIdx.x == 0) exceptional_reciprocal = 0;
  T* smem = reinterpret_cast<T*>(uls_tri_smem);
  const int srow = C + 1;  // padded shared row stride
  T* sA = smem;
  T* sR = sA + C * srow;   // reciprocal diagonal
  T* sX = sR + C;          // wps * C * (wave + 1)
  const long sys = blockIdx.x;
  const int lane = threadIdx.x % wave;
  const int col = static_cast<int>(blockIdx.y) * wps * wave + static_cast<int>(threadIdx.x / wave) * wave + lane;
  const bool active = col < stride;

  // Stage A. Rows and columns at or past n are identity, so they solve to zero.
  for (int idx = threadIdx.x; idx < C * C; idx += blockDim.x) {
    const int i = idx / C;
    const int j = idx - i * C;
    T value = static_cast<T>(0);
    if (i < n && j < n) {
      value = A[sys * n * n + i * n + j];
      if (i == j && unit_diagonal) value = static_cast<T>(1);
    } else if (i == j) {
      value = static_cast<T>(1);
    }
    sA[i * srow + j] = value;
  }
  __syncthreads();
  // A wave has at least C lanes. Each row publishes its reciprocal once.
  if (threadIdx.x < C) {
    const int i = threadIdx.x;
    const T inverse = T(1) / sA[i * srow + i];
    const bool normal = isfinite(inverse) && fabs(inverse) >= std::numeric_limits<T>::min();
    sR[i] = normal ? inverse : T(0);
    if (!normal) atomicExch(&exceptional_reciprocal, 1);
  }
  __syncthreads();

  const int per_warp = C * (wave + 1);
  T* sc = sX + static_cast<int>(threadIdx.x / wave) * per_warp;
  for (int i = 0; i < C; ++i)
    sc[i * (wave + 1) + lane] = (active && i < n) ? B[sys * n * stride + i * stride + col] : static_cast<T>(0);

  // Keep the common substitution loop free of per-row divide checks.
  if (exceptional_reciprocal) {
    uls_triangular_exceptional_sweep<C>(sA, sR, sc + lane, wave + 1, upper);
  } else if (upper) {
    for (int i = C - 1; i >= 0; --i) {
      T sum = T(0);
      for (int j = C - 1; j > i; --j) {
        sum = fma(sA[i * srow + j], sc[j * (wave + 1) + lane], sum);
      }
      sc[i * (wave + 1) + lane] = (sc[i * (wave + 1) + lane] - sum) * sR[i];
    }
  } else {
    for (int i = 0; i < C; ++i) {
      T sum = T(0);
      for (int j = 0; j < i; ++j) {
        sum = fma(sA[i * srow + j], sc[j * (wave + 1) + lane], sum);
      }
      sc[i * (wave + 1) + lane] = (sc[i * (wave + 1) + lane] - sum) * sR[i];
    }
  }

  if (active)
    for (int i = 0; i < n; ++i) X[sys * n * stride + i * stride + col] = sc[i * (wave + 1) + lane];
}


template <typename K>
static void set_dynamic_shared(K kernel, size_t bytes) {
#if defined(USE_ROCM)
  const hipError_t status = hipFuncSetAttribute(
      reinterpret_cast<const void*>(kernel), hipFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  TORCH_CHECK(status == hipSuccess, "hipFuncSetAttribute failed for the triangular solve kernel");
#else
  const cudaError_t status = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
  TORCH_CHECK(status == cudaSuccess, "cudaFuncSetAttribute failed for the triangular solve kernel");
#endif
}

// Column tile and shared-memory budget for one capacity/dtype combination.
struct TriangularPlan {
  int wave;
  int wps;
  int threads;
  size_t shared;
};

TriangularPlan plan_triangular(int capacity, int stride, int wave, size_t element) {
  TriangularPlan plan{};
  plan.wave = wave;
  const size_t triangle = static_cast<size_t>(capacity) * (capacity + 1) * element;
  const size_t diagonal = static_cast<size_t>(capacity) * element;
  const size_t per_warp = static_cast<size_t>(capacity) * (wave + 1) * element;
  const size_t budget = 48 * 1024;
  size_t available = budget > triangle + diagonal ? budget - triangle - diagonal : per_warp;
  int warps = static_cast<int>(available / per_warp);
  if (warps < 1) warps = 1;
  const int wanted = stride > 0 ? (stride + wave - 1) / wave : 1;
  if (warps > wanted) warps = wanted;
  if (warps > 8) warps = 8;
  plan.wps = warps;
  plan.threads = warps * wave;
  plan.shared = triangle + diagonal + static_cast<size_t>(warps) * per_warp;
  return plan;
}

torch::Tensor uls_triangular(torch::Tensor system, torch::Tensor rhs, bool upper, bool unit_diagonal) {
  const c10::cuda::OptionalCUDAGuard guard(system.device());
  const int n = static_cast<int>(system.size(-1));
  const int stride = static_cast<int>(rhs.size(-1));
  auto out = torch::empty(rhs.sizes(), rhs.options());
  const long systems = system.numel() / (static_cast<long>(n) * n);
  if (systems == 0 || stride == 0 || n == 0) return out;

  const int capacity = n <= 16 ? 16 : 32;
  TORCH_CHECK(n <= capacity, "triangular solve supports systems of at most 32 rows, got ", n);
  const int wave = at::cuda::getCurrentDeviceProperties()->warpSize;
  const size_t element = system.element_size();
  const TriangularPlan plan = plan_triangular(capacity, stride, wave, element);
  const long column_tiles = (stride + plan.wps * wave - 1) / (plan.wps * wave);
  const dim3 grid(static_cast<unsigned>(systems), static_cast<unsigned>(column_tiles));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int up = upper ? 1 : 0;
  const int unit = unit_diagonal ? 1 : 0;

#define ULS_TRI(SCALAR, CAP)                                                                       \
  do {                                                                                             \
    set_dynamic_shared(cutlass_uls_triangular_kernel<SCALAR, CAP>, plan.shared);                            \
    cutlass_uls_triangular_kernel<SCALAR, CAP><<<grid, plan.threads, plan.shared, stream>>>(                \
        system.data_ptr<SCALAR>(), rhs.data_ptr<SCALAR>(), out.data_ptr<SCALAR>(), n, stride,        \
        wave, plan.wps, up, unit);                                                                 \
  } while (0)

  if (system.scalar_type() == torch::kFloat64) {
    if (capacity == 16) {
      ULS_TRI(double, 16);
    } else {
      ULS_TRI(double, 32);
    }
  } else if (system.scalar_type() == torch::kFloat32) {
    if (capacity == 16) {
      ULS_TRI(float, 16);
    } else {
      ULS_TRI(float, 32);
    }
  } else {
    TORCH_CHECK(false, "triangular solve supports FP32 and FP64, got ", system.scalar_type());
  }
#undef ULS_TRI
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &uls_forward, "unit lower triangular solve");
  m.def("backsolve", &uls_backsolve, "unit lower triangular transposed solve");
  m.def("dl", &uls_dl, "gradient of the unit lower triangular solve");
  m.def("triangular", &uls_triangular, "general FP32/FP64 triangular solve");
}
