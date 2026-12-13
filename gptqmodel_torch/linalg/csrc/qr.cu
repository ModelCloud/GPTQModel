// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

constexpr int kLanes = 32;
constexpr int kColumnsPerBlock = 8;
constexpr int kThreads = kLanes * kColumnsPerBlock;
constexpr int kMaxRows = 512;
constexpr int kCompactRowsPerLane = 256 / kLanes;

// RDNA4 uses wave32 by default. The explicit subgroup width also keeps
// the two logical warps independent if the HIP toolchain uses wave64.
template <typename T>
__device__ T shuffle_down(T value, int delta) {
#if defined(__HIP_PLATFORM_AMD__)
  return __shfl_down(value, delta, kLanes);
#else
  return __shfl_down_sync(0xffffffffu, value, delta, kLanes);
#endif
}

template <typename T>
__device__ T broadcast(T value) {
#if defined(__HIP_PLATFORM_AMD__)
  return __shfl(value, 0, kLanes);
#else
  return __shfl_sync(0xffffffffu, value, 0, kLanes);
#endif
}

template <typename T>
__device__ T warp_sum(T value) {
  for (int distance = kLanes / 2; distance > 0; distance /= 2) {
    value += shuffle_down(value, distance);
  }
  return broadcast(value);
}

template <typename T>
__device__ T warp_max_abs(T value) {
  for (int distance = kLanes / 2; distance > 0; distance /= 2) {
    const T other = shuffle_down(value, distance);
    // A NaN in either lane must propagate through the reflector.
    value = isnan(other) || other > value ? other : value;
  }
  return broadcast(value);
}

template <typename T, bool UseReciprocal = false>
__device__ void reflector(T* vector, T* tau, int pivot, int rows, int lane) {
  T scale = 0;
  for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
    const T magnitude = abs(vector[row]);
    scale = isnan(magnitude) || magnitude > scale ? magnitude : scale;
  }
  scale = warp_max_abs(scale);
  if (scale == 0) {
    if (lane == 0) {
      tau[pivot] = 0;
    }
    return;
  }

  const T alpha = broadcast(lane == 0 ? vector[pivot] : T(0));
  // Include alpha in the scale before squaring. Compute tau and the
  // reflector tail in scaled units so they also work for tiny pivots.
  scale = abs(alpha) > scale ? abs(alpha) : scale;
  const T inverse_scale = UseReciprocal ? T(1) / scale : T(0);
  const bool multiply = UseReciprocal && isfinite(inverse_scale) &&
      inverse_scale >= std::numeric_limits<T>::min();
  const T alpha_scaled = multiply ? alpha * inverse_scale : alpha / scale;
  T sum = lane == 0 ? alpha_scaled * alpha_scaled : T(0);
  for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
    const T scaled = multiply ? vector[row] * inverse_scale : vector[row] / scale;
    sum = fma(scaled, scaled, sum);
  }
  const T beta_scaled = -copysign(sqrt(warp_sum(sum)), alpha);
  const T coefficient = T(1) - alpha_scaled / beta_scaled;
  const T tail_scale = -T(1) / (beta_scaled * coefficient);
  for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
    const T scaled = multiply ? vector[row] * inverse_scale : vector[row] / scale;
    vector[row] = scaled * tail_scale;
  }
  if (lane == 0) {
    vector[pivot] = beta_scaled * scale;
    tau[pivot] = coefficient;
  }
}

template <typename T, int RowsPerLane = kCompactRowsPerLane>
__device__ void form_q(const T* packed, const T* tau, T* q, int rows,
                       int columns, int column, int lane) {
  T values[RowsPerLane];
  for (int row = lane; row < rows; row += kLanes) {
    values[row / kLanes] = row == column ? T(1) : T(0);
  }

  // If pivot > column, this reflector leaves the original basis vector
  // unchanged. Apply the rest in reverse so Q = H0 H1 ... Hk.
  for (int pivot = column; pivot >= 0; --pivot) {
    const T coefficient = tau[pivot];
    if (coefficient == 0) {
      continue;
    }
    const T* vector = packed + pivot * rows;
    T dot = 0;
    for (int row = lane; row < rows; row += kLanes) {
      if (row >= pivot) {
        dot = fma(row == pivot ? T(1) : vector[row], values[row / kLanes], dot);
      }
    }
    const T scale = coefficient * warp_sum(dot);
    for (int row = lane; row < rows; row += kLanes) {
      if (row >= pivot) {
        values[row / kLanes] = fma(-scale, row == pivot ? T(1) : vector[row],
                                  values[row / kLanes]);
      }
    }
  }

  for (int row = lane; row < rows; row += kLanes) {
    q[row * columns + column] = values[row / kLanes];
  }
}

// Use a column-major private factorization workspace. For small matrices the
// block finishes both outputs in one launch. Larger matrices distribute the
// independent Q columns across blocks and use a per-matrix global workspace
// when the factor cannot fit in shared memory.
template <typename T, bool Shared, bool Fused>
__global__ void factor_kernel(const T* input, T* workspace, T* coefficients,
                              T* q, T* r, int rows, int columns) {
  extern __shared__ double storage[];
  const int matrix_size = rows * columns;
  const int r_size = columns * columns;
  const int64_t input_offset = static_cast<int64_t>(blockIdx.x) * matrix_size;
  const int64_t r_offset = static_cast<int64_t>(blockIdx.x) * r_size;
  input += input_offset;
  r += r_offset;
  T* packed = Shared ? reinterpret_cast<T*>(storage) : workspace + input_offset;
  T* tau = Fused ? reinterpret_cast<T*>(storage) + matrix_size
                 : coefficients + static_cast<int64_t>(blockIdx.x) * columns;

  for (int index = threadIdx.x; index < matrix_size; index += blockDim.x) {
    const int row = index / columns;
    const int column = index % columns;
    packed[column * rows + row] = input[index];
  }
  __syncthreads();

  const int column_group = threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  for (int pivot = 0; pivot < columns; ++pivot) {
    T* vector = packed + pivot * rows;
    if (column_group == 0) {
#if defined(__HIP_PLATFORM_AMD__)
      reflector<T, true>(vector, tau, pivot, rows, lane);
#else
      reflector<T, std::is_same_v<T, double>>(vector, tau, pivot, rows, lane);
#endif
    }
    __syncthreads();

    const T coefficient = tau[pivot];
    if (coefficient != 0) {
      for (int column = pivot + 1 + column_group; column < columns;
           column += kColumnsPerBlock) {
        T* target = packed + column * rows;
        T dot = lane == 0 ? target[pivot] : T(0);
        for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
          dot = fma(vector[row], target[row], dot);
        }
        const T scale = coefficient * warp_sum(dot);
        if (lane == 0) {
          target[pivot] -= scale;
        }
        for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
          target[row] = fma(-scale, vector[row], target[row]);
        }
      }
    }
    __syncthreads();
  }

  for (int index = threadIdx.x; index < r_size; index += blockDim.x) {
    const int row = index / columns;
    const int column = index % columns;
    r[index] = row <= column ? packed[column * rows + row] : T(0);
  }

  if constexpr (Fused) {
    q += input_offset;
    for (int column = column_group; column < columns; column += kColumnsPerBlock) {
      form_q(packed, tau, q, rows, columns, column, lane);
    }
  } else if constexpr (Shared) {
    workspace += input_offset;
    for (int index = threadIdx.x; index < matrix_size; index += blockDim.x) {
      workspace[index] = packed[index];
    }
  }
}

template <typename T, int RowsPerLane>
__global__ void form_q_kernel(const T* workspace, const T* coefficients, T* q,
                              int rows, int columns) {
  const int column = blockIdx.y * kColumnsPerBlock + threadIdx.x / kLanes;
  if (column >= columns) {
    return;
  }
  const int64_t matrix_offset = static_cast<int64_t>(blockIdx.x) * rows * columns;
  const int64_t coefficient_offset = static_cast<int64_t>(blockIdx.x) * columns;
  form_q<T, RowsPerLane>(workspace + matrix_offset, coefficients + coefficient_offset,
         q + matrix_offset, rows, columns, column, threadIdx.x % kLanes);
}

std::tuple<at::Tensor, at::Tensor> qr(const at::Tensor& matrix) {
  TORCH_CHECK(matrix.is_cuda() && matrix.is_contiguous() && !matrix.is_neg() && matrix.dim() >= 2,
              "QR requires a contiguous CUDA or ROCm matrix");
  TORCH_CHECK(matrix.scalar_type() == at::kFloat || matrix.scalar_type() == at::kDouble,
              "QR requires FP32 or FP64");
  const auto rows = matrix.size(-2);
  const auto columns = matrix.size(-1);
  TORCH_CHECK(columns > 0 && columns <= rows && rows <= kMaxRows,
              "QR requires 0 < columns <= rows <= ", kMaxRows);
  const auto batch = matrix.numel() / (rows * columns);
  TORCH_CHECK(batch <= 65535, "QR batch size exceeds 65535");

  const c10::cuda::CUDAGuard guard(matrix.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto r_shape = matrix.sizes().vec();
  r_shape[r_shape.size() - 2] = columns;
  auto q = at::empty(matrix.sizes(), matrix.options());
  auto r = at::empty(r_shape, matrix.options());
  if (batch == 0) {
    return {q, r};
  }
  // Narrow factors can form Q in the factorization block. For wider
  // matrices the extra Q blocks better parallelize the reflector application.
  const bool fused = rows <= 32 || (rows <= 64 && columns <= 16);
  const size_t packed_bytes = rows * columns * matrix.element_size();
  auto workspace = fused ? at::Tensor() : at::empty(matrix.sizes(), matrix.options());
  auto coefficients = fused ? at::Tensor() : at::empty({batch, columns}, matrix.options());

  AT_DISPATCH_FLOATING_TYPES(matrix.scalar_type(), "qr", [&] {
    const auto input = matrix.const_data_ptr<scalar_t>();
    auto q_output = q.mutable_data_ptr<scalar_t>();
    auto r_output = r.mutable_data_ptr<scalar_t>();
    if (fused) {
      const size_t storage_bytes = packed_bytes + columns * sizeof(scalar_t);
      factor_kernel<scalar_t, true, true><<<batch, kThreads, storage_bytes, stream>>>(
          input, nullptr, nullptr, q_output, r_output, rows, columns);
    } else {
      auto packed = workspace.mutable_data_ptr<scalar_t>();
      auto tau = coefficients.mutable_data_ptr<scalar_t>();
      if (packed_bytes <= 64 * 1024) {
#if !defined(__HIP_PLATFORM_AMD__)
        if (packed_bytes > 48 * 1024) {
          C10_CUDA_CHECK(cudaFuncSetAttribute(factor_kernel<scalar_t, true, false>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              64 * 1024));
        }
#endif
        factor_kernel<scalar_t, true, false><<<batch, kThreads, packed_bytes, stream>>>(
            input, packed, tau, nullptr, r_output, rows, columns);
      } else {
        factor_kernel<scalar_t, false, false><<<batch, kThreads, 0, stream>>>(
            input, packed, tau, nullptr, r_output, rows, columns);
      }
      const dim3 grid(batch, (columns + kColumnsPerBlock - 1) / kColumnsPerBlock);
      if (rows <= 256) {
        form_q_kernel<scalar_t, kCompactRowsPerLane><<<grid, kThreads, 0, stream>>>(
            packed, tau, q_output, rows, columns);
      } else {
        form_q_kernel<scalar_t, kMaxRows / kLanes><<<grid, kThreads, 0, stream>>>(
            packed, tau, q_output, rows, columns);
      }
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, r};
}

// Blocked FP64 QR uses compact WY panels of Householder reflectors.
constexpr int kWidePanelColumns = 16;
constexpr int kMaxBlockedRows = 2560;
#if defined(__HIP_PLATFORM_AMD__)
constexpr size_t kPanelSharedBytes = 64 * 1024;
#else
constexpr size_t kPanelSharedBytes = 48 * 1024;
#endif

__global__ void project_kernel(const double* matrix, const double* vectors,
                               double* projection, int leading, int span, int width) {
  const int row = blockIdx.x;
  const int column = blockIdx.y * kColumnsPerBlock + threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  if (column >= width) {
    return;
  }
  const double* lhs = matrix + row * leading;
  const double* rhs = vectors + column * span;
  double dot = 0;
  for (int k = lane; k < span; k += kLanes) {
    dot = fma(lhs[k], rhs[k], dot);
  }
  dot = warp_sum(dot);
  if (lane == 0) {
    projection[row * width + column] = dot;
  }
}

at::Tensor project(const at::Tensor& matrix, const at::Tensor& vectors,
                   at::cuda::CUDAStream stream) {
  const int rows = matrix.size(0);
  const int span = matrix.size(1);
  const int width = vectors.size(0);
  const int leading = matrix.stride(0);
  auto result = at::empty({rows, width}, matrix.options());
  const dim3 grid(rows, (width + kColumnsPerBlock - 1) / kColumnsPerBlock);
  project_kernel<<<grid, kThreads, 0, stream>>>(
      matrix.const_data_ptr<double>(), vectors.const_data_ptr<double>(),
      result.mutable_data_ptr<double>(), leading, span, width);
  return result;
}

__global__ void panel_kernel(double* work, double* vectors, double* tau,
                             int n, int offset, int width) {
  extern __shared__ double storage[];
  const int rows = n - offset;
  const int lane = threadIdx.x % kLanes;
  const int column_group = threadIdx.x / kLanes;
  double* base = work + static_cast<int64_t>(offset) * n + offset;
  const bool use_shared = rows * width * sizeof(double) <= kPanelSharedBytes;
  double* x = use_shared ? storage : base;
  const int leading = use_shared ? rows : n;
  if (use_shared) {
    for (int index = threadIdx.x; index < rows * width; index += blockDim.x) {
      const int column = index / rows;
      const int row = index % rows;
      x[index] = base[column * n + row];
    }
    __syncthreads();
  }
  for (int pivot = 0; pivot < width; ++pivot) {
    double* vector = x + pivot * leading;
    if (column_group == 0) {
      reflector<double, true>(vector, tau, pivot, rows, lane);
    }
    __syncthreads();

    const double coefficient = tau[pivot];
    if (coefficient != 0) {
      for (int column = pivot + 1 + column_group; column < width;
           column += blockDim.x / kLanes) {
        double* target = x + column * leading;
        double dot = lane == 0 ? target[pivot] : 0;
        for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
          dot = fma(vector[row], target[row], dot);
        }
        const double scale = coefficient * warp_sum(dot);
        if (lane == 0) {
          target[pivot] -= scale;
        }
        for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
          target[row] = fma(-scale, vector[row], target[row]);
        }
      }
    }
    __syncthreads();
  }

  for (int index = threadIdx.x; index < width * rows; index += blockDim.x) {
    const int column = index / rows;
    const int row = index % rows;
    const double entry = x[column * leading + row];
    vectors[index] = row > column ? entry : double(row == column);
    if (use_shared) {
      base[column * n + row] = entry;
    }
  }
}

// Build each small T redundantly per block, then apply it to a coalesced
// strip of V. The panel no longer needs a global T or a separate GEMM.
__global__ void wy_kernel(const double* gram, const double* tau, const double* vectors,
                          double* w, int width, int span) {
  extern __shared__ double triangular[];
  const int row = threadIdx.x;
  for (int column = 0; column < width; ++column) {
    if (row < width) {
      if (row < column) {
        double dot = 0;
        for (int k = row; k < column; ++k) {
          dot = fma(triangular[row * width + k], gram[k * width + column], dot);
        }
        triangular[row * width + column] = -tau[column] * dot;
      } else if (row == column) {
        triangular[row * width + column] = tau[column];
      }
    }
    __syncthreads();
  }

  const int coordinate = blockIdx.x * blockDim.x + threadIdx.x;
  if (coordinate < span) {
    for (int column = 0; column < width; ++column) {
      double value = 0;
      for (int k = column; k < width; ++k) {
        value = fma(triangular[column * width + k], vectors[k * span + coordinate], value);
      }
      w[column * span + coordinate] = value;
    }
  }
}

std::tuple<at::Tensor, at::Tensor> qr_blocked(const at::Tensor& matrix) {
  TORCH_CHECK(matrix.is_cuda() && matrix.is_contiguous() && !matrix.is_neg() &&
              matrix.dim() == 2 && matrix.scalar_type() == at::kDouble &&
              matrix.size(0) == matrix.size(1), "Blocked QR requires a square contiguous FP64 GPU input");
  const int n = matrix.size(0);
  TORCH_CHECK(n >= 8 && n <= kMaxBlockedRows, "Unsupported QR matrix size");
#if defined(__HIP_PLATFORM_AMD__)
  const int panel_columns = n <= 512 ? kWidePanelColumns : kColumnsPerBlock;
#else
  constexpr int panel_columns = kWidePanelColumns;
#endif

  const c10::cuda::CUDAGuard guard(matrix.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  // Keep the packed factor and the columns of V and W in transposed
  // (column-major) storage throughout both passes.
  auto work = matrix.transpose(0, 1).contiguous();
  std::vector<std::pair<at::Tensor, at::Tensor>> panels;
  panels.reserve((n + panel_columns - 1) / panel_columns);
  for (int offset = 0; offset < n; offset += panel_columns) {
    const auto width = std::min(n - offset, panel_columns);
    auto v = at::empty({width, n - offset}, matrix.options());
    auto tau = at::empty({width}, matrix.options());
    const size_t panel_bytes = (n - offset) * width * sizeof(double);
    const size_t shared_bytes = panel_bytes <= kPanelSharedBytes ? panel_bytes : 0;
    panel_kernel<<<1, kThreads, shared_bytes, stream>>>(
        work.mutable_data_ptr<double>(), v.mutable_data_ptr<double>(),
        tau.mutable_data_ptr<double>(), n, offset, width);
    // Build the WY factor H0 ... Hk = I - V T V^T with W = V T^T.
    auto gram = project(v, v, stream);
    auto w = at::empty_like(v);
    constexpr int threads = 128;
    const int span = n - offset;
    wy_kernel<<<(span + threads - 1) / threads, threads, width * width * sizeof(double), stream>>>(
        gram.const_data_ptr<double>(), tau.const_data_ptr<double>(), v.const_data_ptr<double>(),
        w.mutable_data_ptr<double>(), width, span);
    if (n - offset > width) {
      auto trailing = work.slice(0, offset + width).slice(1, offset);
      // Apply the current panel's reflectors to the trailing columns.
      auto projection = project(trailing, v, stream);
      trailing.addmm_(projection, w, 1.0, -1.0);
    }
    panels.emplace_back(std::move(v), std::move(w));
  }
  // Replay the panels from the last to the first. Earlier columns of
  // each identity tile have no overlap with the current reflectors.
  auto q_transpose = at::eye(n, matrix.options());
  for (int i = static_cast<int>(panels.size()) - 1; i >= 0; --i) {
    const auto& [v, w] = panels[i];
    int offset = i * panel_columns;
    auto q_tile = q_transpose.slice(0, offset).slice(1, offset);
    auto projection = project(q_tile, w, stream);
    q_tile.addmm_(projection, v, 1.0, -1.0);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q_transpose.transpose(0, 1), work.transpose(0, 1).triu()};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m, pybind11::mod_gil_not_used()) {
  m.def("qr", &qr, "Reduced Householder QR");
  m.def("qr_blocked", &qr_blocked, "Reduced blocked FP64 Householder QR");
}
