// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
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

template <typename T>
__device__ void apply_reflector(const T* vector, T* target, T coefficient,
                                int pivot, int rows, int lane) {
  T dot = lane == 0 ? target[pivot] : T(0);
  for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
    dot = fma(vector[row], target[row], dot);
  }
  const T scale = coefficient * warp_sum(dot);
  if (isfinite(scale)) {
    if (lane == 0) {
      target[pivot] -= scale;
    }
    for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
      target[row] = fma(-scale, vector[row], target[row]);
    }
    return;
  }

  // Recompute the reflector update in exact power-of-two scaled units when the
  // intermediate dot product or tau * dot overflows for large finite columns.
  constexpr T kDownScale = T(0x1p-20);
  constexpr T kUpScale = T(0x1p20);
  T scaled_dot = lane == 0 ? target[pivot] * kDownScale : T(0);
  for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
    scaled_dot = fma(vector[row], target[row] * kDownScale, scaled_dot);
  }
  const T scaled = coefficient * warp_sum(scaled_dot);
  if (lane == 0) {
    const T unscaled = scaled * kUpScale;
    target[pivot] = isfinite(unscaled)
        ? (target[pivot] - unscaled)
        : (target[pivot] * kDownScale - scaled) * kUpScale;
  }
  for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
    const T unscaled_step = (scaled * vector[row]) * kUpScale;
    if (isfinite(unscaled_step)) {
      target[row] -= unscaled_step;
    } else {
      target[row] = fma(-scaled, vector[row], target[row] * kDownScale) * kUpScale;
    }
  }
}

// Each lane keeps a fixed number of Q coefficients in registers.
template <typename T, int RowsPerLane>
__device__ void form_q(const T* packed, const T* tau, T* q, int rows,
                                int pivots, int q_columns, int column, int lane) {
  T values[RowsPerLane];
#pragma unroll
  for (int slot = 0; slot < RowsPerLane; ++slot) {
    values[slot] = lane + slot * kLanes == column ? T(1) : T(0);
  }

  // Reflectors after this column leave its original basis vector unchanged.
  for (int pivot = min(column, pivots - 1); pivot >= 0; --pivot) {
    const T coefficient = tau[pivot];
    if (coefficient == 0) {
      continue;
    }
    const T* vector = packed + pivot * rows;
    T dot = 0;
#pragma unroll
    for (int slot = 0; slot < RowsPerLane; ++slot) {
      const int row = lane + slot * kLanes;
      if (row < rows && row >= pivot) {
        dot = fma(row == pivot ? T(1) : vector[row], values[slot], dot);
      }
    }
    const T scale = coefficient * warp_sum(dot);
#pragma unroll
    for (int slot = 0; slot < RowsPerLane; ++slot) {
      const int row = lane + slot * kLanes;
      if (row < rows && row >= pivot) {
        values[slot] = fma(-scale, row == pivot ? T(1) : vector[row], values[slot]);
      }
    }
  }

#pragma unroll
  for (int slot = 0; slot < RowsPerLane; ++slot) {
    const int row = lane + slot * kLanes;
    if (row < rows) {
      q[row * q_columns + column] = values[slot];
    }
  }
}

// Use a column-major private factorization workspace. For small matrices the
// block finishes both outputs in one launch. Larger matrices distribute the
// independent Q columns across blocks and use a per-matrix global workspace
// when the factor cannot fit in shared memory.
template <typename T, bool Shared, bool Fused, int Groups = kColumnsPerBlock, int Slots = 0, bool WriteR = true>
__global__ void cutlass_factor_kernel(const T* input, T* workspace, T* coefficients,
                              T* q, T* r, int rows, int columns, int q_columns) {
  extern __shared__ double storage[];
  const int matrix_size = rows * columns;
  const int pivots = min(rows, columns);
  const int r_size = q_columns * columns;
  const int64_t input_offset = static_cast<int64_t>(blockIdx.x) * matrix_size;
  const int64_t r_offset = static_cast<int64_t>(blockIdx.x) * r_size;
  input += input_offset;
  if constexpr (WriteR) {
    r += r_offset;
  }
  T* packed = Shared ? reinterpret_cast<T*>(storage) : workspace + input_offset;
  T* tau = Fused ? reinterpret_cast<T*>(storage) + matrix_size
                 : coefficients + static_cast<int64_t>(blockIdx.x) * pivots;

  for (int index = threadIdx.x; index < matrix_size; index += blockDim.x) {
    const int row = index / columns;
    const int column = index % columns;
    packed[column * rows + row] = input[index];
  }
  __syncthreads();

  const int column_group = threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  for (int pivot = 0; pivot < pivots; ++pivot) {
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
           column += Groups) {
        apply_reflector(vector, packed + column * rows, coefficient, pivot, rows, lane);
      }
    }
    __syncthreads();
  }

  if constexpr (WriteR) {
    for (int index = threadIdx.x; index < r_size; index += blockDim.x) {
      const int row = index / columns;
      const int column = index % columns;
      r[index] = row <= column ? packed[column * rows + row] : T(0);
    }
  }

  if constexpr (Fused) {
    q += static_cast<int64_t>(blockIdx.x) * rows * q_columns;
    for (int column = column_group; column < q_columns; column += Groups) {
      form_q<T, Slots>(packed, tau, q, rows, pivots, q_columns, column, lane);
    }
  } else if constexpr (Shared) {
    workspace += input_offset;
    for (int index = threadIdx.x; index < matrix_size; index += blockDim.x) {
      workspace[index] = packed[index];
    }
  }
}

template <typename T, int RowsPerLane>
__global__ void cutlass_form_q_kernel(const T* workspace, const T* coefficients, T* q,
                              int rows, int columns, int q_columns) {
  const int column = blockIdx.y * kColumnsPerBlock + threadIdx.x / kLanes;
  if (column >= q_columns) {
    return;
  }
  const int64_t matrix_offset = static_cast<int64_t>(blockIdx.x) * rows * columns;
  const int pivots = min(rows, columns);
  const int64_t coefficient_offset = static_cast<int64_t>(blockIdx.x) * pivots;
  const int64_t q_offset = static_cast<int64_t>(blockIdx.x) * rows * q_columns;
  form_q<T, RowsPerLane>(workspace + matrix_offset, coefficients + coefficient_offset,
      q + q_offset, rows, pivots, q_columns, column, threadIdx.x % kLanes);
}

#if !defined(__HIP_PLATFORM_AMD__)
// Reduced QR with q_columns == columns keeps the packed reflectors in the Q
// output buffer. Every block computes its Q columns into registers first, then
// a per-matrix arrival counter releases all writes so no block overwrites a
// reflector another block is still reading. The arithmetic and reflector order
// match form_q exactly.
template <typename T, int RowsPerLane, int ColumnsPerBlock>
__global__ void cutlass_form_q_inplace_kernel(T* buffer, const T* coefficients, int* barriers,
                                              int rows, int columns, int q_columns,
                                              int column_groups) {
  const int column = (threadIdx.x / kLanes) * column_groups + blockIdx.y;
  const int lane = threadIdx.x % kLanes;
  const int64_t matrix_offset = static_cast<int64_t>(blockIdx.x) * rows * columns;
  T* matrix = buffer + matrix_offset;
  const int pivots = min(rows, columns);
  const T* tau = coefficients + static_cast<int64_t>(blockIdx.x) * pivots;
  T values[RowsPerLane];
  if (column < q_columns) {
    for (int slot = 0; slot < RowsPerLane; ++slot) {
      values[slot] = lane + slot * kLanes == column ? T(1) : T(0);
    }
    for (int pivot = min(column, pivots - 1); pivot >= 0; --pivot) {
      const T coefficient = tau[pivot];
      if (coefficient == 0) {
        continue;
      }
      const T* vector = matrix + pivot * rows;
      T dot = 0;
#pragma unroll
      for (int slot = 0; slot < RowsPerLane; ++slot) {
        const int row = lane + slot * kLanes;
        if (row < rows && row >= pivot) {
          dot = fma(row == pivot ? T(1) : vector[row], values[slot], dot);
        }
      }
      const T scale = coefficient * warp_sum(dot);
#pragma unroll
      for (int slot = 0; slot < RowsPerLane; ++slot) {
        const int row = lane + slot * kLanes;
        if (row < rows && row >= pivot) {
          values[slot] = fma(-scale, row == pivot ? T(1) : vector[row], values[slot]);
        }
      }
    }
  }
  // Per-matrix arrival counter: all blocks of this matrix must finish their
  // reads of the packed reflectors before any block overwrites the buffer.
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(barriers + blockIdx.x, 1);
    volatile int* arrival = barriers + blockIdx.x;
    while (*arrival < column_groups) {
      __nanosleep(64);
    }
  }
  __syncthreads();
  if (column < q_columns) {
    T* output = buffer + static_cast<int64_t>(blockIdx.x) * rows * q_columns;
#pragma unroll
    for (int slot = 0, row = lane; slot < RowsPerLane; ++slot, row += kLanes) {
      if (row < rows) {
        output[row * q_columns + column] = values[slot];
      }
    }
  }
}

template <typename T, int RowsPerLane, int ColumnsPerBlock>
int inplace_capacity(int device, int threads) {
  static std::atomic<int> capacity_cache[256];
  int capacity = capacity_cache[device & 255].load(std::memory_order_relaxed);
  if (capacity == 0) {
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    int active_blocks = 0;
    int cooperative = 0;
    const auto kernel = cutlass_form_q_inplace_kernel<T, RowsPerLane, ColumnsPerBlock>;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, kernel, threads, 0) != cudaSuccess
        || cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device) != cudaSuccess
        || !cooperative) {
      cudaGetLastError();
      capacity = -1;
    } else {
      capacity = active_blocks * properties->multiProcessorCount;
    }
    capacity_cache[device & 255].store(capacity, std::memory_order_relaxed);
  }
  return capacity;
}

template <typename T, int RowsPerLane, int ColumnsPerBlock>
bool launch_form_q_inplace(T* buffer, const T* tau, int* barriers, int batch, int rows, int columns,
                           int q_columns, cudaStream_t stream) {
  const dim3 grid(batch, (q_columns + ColumnsPerBlock - 1) / ColumnsPerBlock);
  const auto kernel = cutlass_form_q_inplace_kernel<T, RowsPerLane, ColumnsPerBlock>;
  const int threads = ColumnsPerBlock * kLanes;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const int capacity = inplace_capacity<T, RowsPerLane, ColumnsPerBlock>(device, threads);
  if (capacity < 0 || static_cast<int64_t>(grid.x) * grid.y > capacity) {
    return false;
  }
  T* buffer_arg = buffer;
  const T* tau_arg = tau;
  int* barriers_arg = barriers;
  int rows_arg = rows;
  int columns_arg = columns;
  int q_columns_arg = q_columns;
  int groups_arg = grid.y;
  void* arguments[] = {&buffer_arg, &tau_arg, &barriers_arg, &rows_arg, &columns_arg,
                       &q_columns_arg, &groups_arg};
  const cudaError_t status = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(kernel), grid, dim3(threads), arguments, 0, stream);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

template <typename T>
bool inplace_capacity_ok(int batch, int rows, int q_columns) {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const int grid_y = (q_columns + kColumnsPerBlock - 1) / kColumnsPerBlock;
  const int blocks = batch * grid_y;
  const int threads = kColumnsPerBlock * kLanes;
  if (rows <= 64) {
    return inplace_capacity<T, 2, kColumnsPerBlock>(device, threads) >= blocks;
  }
  if (rows <= 128) {
    return inplace_capacity<T, 4, kColumnsPerBlock>(device, threads) >= blocks;
  }
  if (rows <= 256) {
    return inplace_capacity<T, 8, kColumnsPerBlock>(device, threads) >= blocks;
  }
  return inplace_capacity<T, 16, kColumnsPerBlock>(device, threads) >= blocks;
}
#endif

template <typename T>
__global__ void cutlass_zero_lower_kernel(T* storage, int rows, int columns, int batch) {
  const int row = blockIdx.x * 16 + threadIdx.x;
  const int column = blockIdx.y * 16 + threadIdx.y;
  if (column < columns && row < rows && row > column) {
    const int64_t index = (static_cast<int64_t>(blockIdx.z) * columns + column) * rows + row;
    storage[index] = T(0);
  }
}

template <typename T, int Groups, bool WriteR = true>
void launch_compact_factor_to(const T* input, T* packed, T* tau, T* r, int batch, int rows,
                              int columns, int q_columns, size_t packed_bytes, cudaStream_t stream) {
  if (packed_bytes <= 64 * 1024) {
#if !defined(__HIP_PLATFORM_AMD__)
    if (packed_bytes > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          cutlass_factor_kernel<T, true, false, Groups, 0, WriteR>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    }
#endif
    cutlass_factor_kernel<T, true, false, Groups, 0, WriteR><<<batch, Groups * kLanes, packed_bytes, stream>>>(
        input, packed, tau, nullptr, r, rows, columns, q_columns);
  } else {
    cutlass_factor_kernel<T, false, false, Groups, 0, WriteR><<<batch, Groups * kLanes, 0, stream>>>(
        input, packed, tau, nullptr, r, rows, columns, q_columns);
  }
}

template <typename T>
void launch_form_q(const T* packed, const T* tau, T* output, int batch, int rows,
                             int columns, int q_columns, cudaStream_t stream) {
  const dim3 grid(batch, (q_columns + kColumnsPerBlock - 1) / kColumnsPerBlock);
  if (rows <= 64) {
    cutlass_form_q_kernel<T, 2><<<grid, kThreads, 0, stream>>>(
        packed, tau, output, rows, columns, q_columns);
  } else if (rows <= 128) {
    cutlass_form_q_kernel<T, 4><<<grid, kThreads, 0, stream>>>(
        packed, tau, output, rows, columns, q_columns);
  } else if (rows <= 256) {
    cutlass_form_q_kernel<T, 8><<<grid, kThreads, 0, stream>>>(
        packed, tau, output, rows, columns, q_columns);
  } else {
    cutlass_form_q_kernel<T, 16><<<grid, kThreads, 0, stream>>>(
        packed, tau, output, rows, columns, q_columns);
  }
}

#if !defined(__HIP_PLATFORM_AMD__)
template <typename T>
bool launch_form_q_inplace(T* buffer, const T* tau, int* barriers, int batch, int rows, int columns,
                           int q_columns, cudaStream_t stream) {
  if (rows <= 64) {
    return launch_form_q_inplace<T, 2, kColumnsPerBlock>(
        buffer, tau, barriers, batch, rows, columns, q_columns, stream);
  }
  if (rows <= 128) {
    return launch_form_q_inplace<T, 4, kColumnsPerBlock>(
        buffer, tau, barriers, batch, rows, columns, q_columns, stream);
  }
  if (rows <= 256) {
    return launch_form_q_inplace<T, 8, kColumnsPerBlock>(
        buffer, tau, barriers, batch, rows, columns, q_columns, stream);
  }
  return launch_form_q_inplace<T, 16, kColumnsPerBlock>(
      buffer, tau, barriers, batch, rows, columns, q_columns, stream);
}
#endif

std::tuple<at::Tensor, at::Tensor> qr(const at::Tensor& matrix, bool complete) {
  TORCH_CHECK(matrix.is_cuda() && matrix.is_contiguous() && !matrix.is_neg() && matrix.dim() >= 2,
              "QR requires a contiguous CUDA or ROCm matrix");
  TORCH_CHECK(matrix.scalar_type() == at::kFloat || matrix.scalar_type() == at::kDouble,
              "QR requires FP32 or FP64");
  const auto rows = matrix.size(-2);
  const auto columns = matrix.size(-1);
  TORCH_CHECK(rows > 0 && columns > 0 && rows <= kMaxRows && columns <= kMaxRows,
              "QR requires both matrix dimensions in [1, ", kMaxRows, "]");
  const auto batch = matrix.numel() / (rows * columns);
  TORCH_CHECK(batch <= 65535, "QR batch size exceeds 65535");

  const c10::cuda::CUDAGuard guard(matrix.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int pivots = std::min(rows, columns);
  const int q_columns = complete ? rows : pivots;
  auto r_shape = matrix.sizes().vec();
  auto q_shape = r_shape;
  r_shape[r_shape.size() - 2] = q_columns;
  q_shape.back() = q_columns;
  if (batch == 0) {
    return {at::empty(q_shape, matrix.options()), at::empty(r_shape, matrix.options())};
  }
  // Narrow factors can form Q in the factorization block. For wider
  // matrices the extra Q blocks better parallelize the reflector application.
#if defined(__HIP_PLATFORM_AMD__)
  constexpr int fused_columns = 32;
#else
  constexpr int fused_columns = 16;
#endif
  const bool fused = (rows <= 32 && columns <= 128) || (rows <= 64 && columns <= fused_columns);
  const size_t packed_bytes = rows * columns * matrix.element_size();
  const bool tall_reduced = rows > columns && q_columns == columns;
  auto q = at::empty(q_shape, matrix.options());
  at::Tensor r;

  AT_DISPATCH_FLOATING_TYPES(matrix.scalar_type(), "qr", [&] {
    const auto input = matrix.const_data_ptr<scalar_t>();
    auto q_output = q.mutable_data_ptr<scalar_t>();
    scalar_t* r_output = nullptr;
    const bool packed_in_q = q_columns == columns;
    const bool direct_r = q_columns == rows;
    const size_t workspace_bytes =
        static_cast<size_t>(batch) * rows * columns * sizeof(scalar_t);
    bool in_place = false;
#if !defined(__HIP_PLATFORM_AMD__)
    const int inplace_blocks = batch * ((q_columns + kColumnsPerBlock - 1) / kColumnsPerBlock);
    if (packed_in_q && workspace_bytes >= 1024 * 1024 &&
        (!tall_reduced || batch <= 16) && inplace_blocks <= 256) {
      in_place = inplace_capacity_ok<scalar_t>(batch, rows, q_columns);
    }
#endif
    if (fused) {
      r = at::empty(r_shape, matrix.options());
      r_output = r.mutable_data_ptr<scalar_t>();
      const size_t storage_bytes = packed_bytes + pivots * sizeof(scalar_t);
      if (rows <= 32) {
        cutlass_factor_kernel<scalar_t, true, true, kColumnsPerBlock, 1><<<batch, kThreads, storage_bytes, stream>>>(
            input, nullptr, nullptr, q_output, r_output, rows, columns, q_columns);
      } else {
        cutlass_factor_kernel<scalar_t, true, true, kColumnsPerBlock, 2><<<batch, kThreads, storage_bytes, stream>>>(
            input, nullptr, nullptr, q_output, r_output, rows, columns, q_columns);
      }
    } else if (packed_in_q && in_place) {
#if !defined(__HIP_PLATFORM_AMD__)
      // The packed reflectors fit in the Q output buffer. Factor directly into
      // Q and write R to its own output, then form Q in place over the packed
      // buffer.
      r = at::empty(r_shape, matrix.options());
      r_output = r.mutable_data_ptr<scalar_t>();
      auto coefficients = at::empty({batch, pivots}, matrix.options());
      auto tau = coefficients.mutable_data_ptr<scalar_t>();
      auto packed = q.mutable_data_ptr<scalar_t>();
      auto barriers = at::empty({batch}, matrix.options().dtype(at::kInt));
      int* barrier_ptr = barriers.mutable_data_ptr<int>();
      C10_CUDA_CHECK(cudaMemsetAsync(
          barrier_ptr, 0, static_cast<size_t>(batch) * sizeof(int), stream));
      if (columns >= 48) {
        launch_compact_factor_to<scalar_t, 16>(
            input, packed, tau, r_output, batch, rows, columns, q_columns, packed_bytes, stream);
      } else {
        launch_compact_factor_to<scalar_t, kColumnsPerBlock>(
            input, packed, tau, r_output, batch, rows, columns, q_columns, packed_bytes, stream);
      }
      if (!launch_form_q_inplace(packed, tau, barrier_ptr, batch, rows, columns,
                                 q_columns, stream)) {
        auto workspace = at::empty(matrix.sizes(), matrix.options());
        C10_CUDA_CHECK(cudaMemcpyAsync(
            workspace.mutable_data_ptr<scalar_t>(), packed,
            static_cast<size_t>(batch) * rows * columns * sizeof(scalar_t),
            cudaMemcpyDeviceToDevice, stream));
        launch_form_q(workspace.const_data_ptr<scalar_t>(), tau, q_output, batch, rows, columns,
                      q_columns, stream);
      }
#endif
    } else if (direct_r) {
      // The R output has exactly the packed-factor size for square, complete
      // and wide shapes. Factor directly into that buffer, form Q into its
      // own output, then clear the reflector lower triangle in place.
      auto storage_shape = matrix.sizes().vec();
      std::swap(storage_shape[storage_shape.size() - 2], storage_shape[storage_shape.size() - 1]);
      auto r_storage = at::empty(storage_shape, matrix.options());
      auto coefficients = at::empty({batch, pivots}, matrix.options());
      auto packed = r_storage.mutable_data_ptr<scalar_t>();
      auto tau = coefficients.mutable_data_ptr<scalar_t>();
      if (columns >= 48) {
        launch_compact_factor_to<scalar_t, 16, false>(
            input, packed, tau, nullptr, batch, rows, columns, q_columns, packed_bytes, stream);
      } else {
        launch_compact_factor_to<scalar_t, kColumnsPerBlock, false>(
            input, packed, tau, nullptr, batch, rows, columns, q_columns, packed_bytes, stream);
      }
      launch_form_q(packed, tau, q_output, batch, rows, columns, q_columns, stream);
      const dim3 zero_grid((rows + 15) / 16, (columns + 15) / 16, batch);
      cutlass_zero_lower_kernel<scalar_t><<<zero_grid, dim3(16, 16), 0, stream>>>(
          packed, rows, columns, batch);
      r = r_storage.transpose(-2, -1);
    } else {
      r = at::empty(r_shape, matrix.options());
      r_output = r.mutable_data_ptr<scalar_t>();
      auto coefficients = at::empty({batch, pivots}, matrix.options());
      auto tau = coefficients.mutable_data_ptr<scalar_t>();
      auto workspace = at::empty(matrix.sizes(), matrix.options());
      auto packed = workspace.mutable_data_ptr<scalar_t>();
      if (columns >= 48) {
        launch_compact_factor_to<scalar_t, 16>(
            input, packed, tau, r_output, batch, rows, columns, q_columns, packed_bytes, stream);
      } else {
        launch_compact_factor_to<scalar_t, kColumnsPerBlock>(
            input, packed, tau, r_output, batch, rows, columns, q_columns, packed_bytes, stream);
      }
      launch_form_q(packed, tau, q_output, batch, rows, columns, q_columns, stream);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, r};
}

// Blocked FP64 QR uses compact WY panels of Householder reflectors.
constexpr int kPanelColumns = 8;
constexpr int kMaxBlockedRows = 2560;
#if defined(__HIP_PLATFORM_AMD__)
constexpr size_t kPanelSharedBytes = 64 * 1024;
#else
constexpr size_t kPanelSharedBytes = 48 * 1024;
#endif

__global__ void cutlass_panel_kernel(double* work, double* tau, double* gram,
                             int n, int offset, int width, int gram_stride) {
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

    // One warp owns each other panel column. Earlier columns contribute
    // the upper Gram entries needed by WY. Later columns receive the update.
    if (column_group < pivot) {
      const double* previous = x + column_group * leading;
      double dot = lane == 0 ? previous[pivot] : 0;
      for (int row = pivot + 1 + lane; row < rows; row += kLanes) {
        dot = fma(previous[row], vector[row], dot);
      }
      dot = warp_sum(dot);
      if (lane == 0) {
        gram[column_group * gram_stride + pivot] = dot;
      }
    } else if (column_group + 1 < width && tau[pivot] != 0) {
      apply_reflector(vector, x + (column_group + 1) * leading, tau[pivot], pivot, rows, lane);
    }
    __syncthreads();
  }

  for (int index = threadIdx.x; index < width * rows; index += blockDim.x) {
    const int column = index / rows;
    const int row = index % rows;
    const double entry = x[column * leading + row];
    if (use_shared) {
      base[column * n + row] = entry;
    }
  }
}

// Build each small T redundantly per block, then apply it to a coalesced
// strip of V. The panel no longer needs a global T or a separate GEMM.
// The reflectors stay in the lower triangle of `work`; their implicit unit
// diagonal and zero upper triangle are supplied here instead of storing a
// second copy of V for every panel.
__global__ void cutlass_wy_kernel(const double* gram, int gram_stride, const double* tau,
                          const double* vectors, int vector_stride, double* w,
                          int update_stride, int width, int span) {
  extern __shared__ double triangular[];
  const int row = threadIdx.x;
  for (int column = 0; column < width; ++column) {
    if (row < width) {
      if (row < column) {
        double dot = 0;
        for (int k = row; k < column; ++k) {
          dot = fma(triangular[row * width + k], gram[k * gram_stride + column], dot);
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
        const double vector = coordinate > k
            ? vectors[k * vector_stride + coordinate]
            : (coordinate == k ? 1.0 : 0.0);
        value = fma(triangular[column * width + k], vector, value);
      }
      w[column * update_stride + coordinate] = value;
    }
  }
}

// Project and update one row in the same block. All projection loads
// finish before the first update can overwrite the row.
template <bool Implicit>
__device__ double load_vector(const double* vectors, int stride, int column, int coordinate) {
  if constexpr (Implicit) {
    return coordinate > column
        ? vectors[column * stride + coordinate]
        : (coordinate == column ? 1.0 : 0.0);
  }
  return vectors[column * stride + coordinate];
}

template <bool VectorsImplicit, bool UpdateImplicit>
__global__ void cutlass_apply_wy_kernel(double* matrix, const double* vectors, int vector_stride,
                                const double* update, int update_stride,
                                int leading, int span, int width) {
  constexpr double kWyScaleThreshold = 0x1p960;
  constexpr double kWyDownScale = 0x1p-64;
  constexpr double kWyUpScale = 0x1p64;
  __shared__ double dots[kPanelColumns];
  double* row = matrix + static_cast<int64_t>(blockIdx.x) * leading;
  const int lane = threadIdx.x % kLanes;
  const int group = threadIdx.x / kLanes;
  bool local_scaled = false;
  if (group < width) {
    double dot = 0;
    for (int k = lane; k < span; k += kLanes) {
      const double vector = load_vector<VectorsImplicit>(vectors, vector_stride, group, k);
      dot = fma(row[k], vector, dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) {
      dots[group] = dot;
      local_scaled = !isfinite(dot) || abs(dot) > kWyScaleThreshold;
    }
  }
  // Publish the projection and agree on the retry before any warp overwrites it.
  if (!__syncthreads_or(local_scaled)) {
    for (int coordinate = threadIdx.x; coordinate < span; coordinate += kThreads) {
      double change = 0;
#pragma unroll
      for (int column = 0; column < kPanelColumns; ++column) {
        if (column < width) {
          change = fma(dots[column],
                       load_vector<UpdateImplicit>(update, update_stride, column, coordinate),
                       change);
        }
      }
      row[coordinate] -= change;
    }
    return;
  }

  // Recompute the WY projection and update in exact power-of-two scaled units
  // when a large finite row would overflow dots or dots * update.
  if (group < width) {
    double dot = 0;
    for (int k = lane; k < span; k += kLanes) {
      const double vector = load_vector<VectorsImplicit>(vectors, vector_stride, group, k);
      dot = fma(row[k] * kWyDownScale, vector, dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) {
      dots[group] = dot;
    }
  }
  __syncthreads();

  for (int coordinate = threadIdx.x; coordinate < span; coordinate += kThreads) {
    double scaled_change = 0;
#pragma unroll
    for (int column = 0; column < kPanelColumns; ++column) {
      if (column < width) {
        scaled_change = fma(dots[column],
                             load_vector<UpdateImplicit>(update, update_stride, column, coordinate),
                             scaled_change);
      }
    }
    const double unscaled_change = scaled_change * kWyUpScale;
    if (isfinite(unscaled_change)) {
      row[coordinate] -= unscaled_change;
    } else {
      row[coordinate] = (row[coordinate] * kWyDownScale - scaled_change) * kWyUpScale;
    }
  }
}

template <bool VectorsImplicit, bool UpdateImplicit>
void apply_panel(at::Tensor& matrix, const double* vectors, int vector_stride,
                 const double* update, int update_stride, int width,
                 at::cuda::CUDAStream stream) {
  cutlass_apply_wy_kernel<VectorsImplicit, UpdateImplicit><<<matrix.size(0), kThreads, 0, stream>>>(
      matrix.mutable_data_ptr<double>(), vectors, vector_stride, update, update_stride,
      matrix.stride(0), matrix.size(1), width);
}

// Replace the transposed factor `work` with its contiguous upper triangle.
// Each pair is visited once: the upper entry takes the lower entry's value and
// the lower entry is cleared, with no extra full-size tensor.
__global__ void cutlass_transpose_triu_kernel(double* work, int n) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int column = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < column && column < n) {
    const int64_t upper = static_cast<int64_t>(row) * n + column;
    const int64_t lower = static_cast<int64_t>(column) * n + row;
    work[upper] = work[lower];
    work[lower] = 0.0;
  }
}

std::tuple<at::Tensor, at::Tensor> qr_blocked(const at::Tensor& matrix) {
  TORCH_CHECK(matrix.is_cuda() && matrix.is_contiguous() && !matrix.is_neg() &&
              matrix.dim() == 2 && matrix.scalar_type() == at::kDouble &&
              matrix.size(0) == matrix.size(1), "Blocked QR requires a square contiguous FP64 GPU input");
  const int n = matrix.size(0);
  TORCH_CHECK(n >= 8 && n <= kMaxBlockedRows, "Unsupported QR matrix size");
  const c10::cuda::CUDAGuard guard(matrix.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  // Keep the packed factor and reflectors in transposed (column-major)
  // storage throughout both passes. The lower triangle of each panel is V
  // itself, so only the small Gram/tau tables and one WY scratch panel
  // survive between passes.
  auto work = matrix.transpose(0, 1).contiguous();
  const int panel_count = (n + kPanelColumns - 1) / kPanelColumns;
  auto tau = at::empty({panel_count, kPanelColumns}, matrix.options());
  auto gram = at::empty({panel_count, kPanelColumns, kPanelColumns}, matrix.options());
  // One panel's WY update is all a pass needs: factorization applies it to
  // the trailing columns immediately, and Q replay recomputes it from the
  // stored reflectors, tau and Gram. Keeping every panel's W would add about
  // n^2 / 2 doubles beside the factor and the Q output.
  auto update = at::empty({int64_t(n) * kPanelColumns}, matrix.options());
  auto* work_data = work.mutable_data_ptr<double>();
  auto* tau_data = tau.mutable_data_ptr<double>();
  auto* gram_data = gram.mutable_data_ptr<double>();
  auto* update_data = update.mutable_data_ptr<double>();
  constexpr int threads = 128;
  for (int panel = 0; panel < panel_count; ++panel) {
    const int offset = panel * kPanelColumns;
    const int width = std::min(n - offset, kPanelColumns);
    const int span = n - offset;
    const int64_t work_offset = static_cast<int64_t>(offset) * n + offset;
    const int64_t tau_offset = static_cast<int64_t>(panel) * kPanelColumns;
    const int64_t gram_offset = static_cast<int64_t>(panel) * kPanelColumns * kPanelColumns;
    const size_t panel_bytes = (n - offset) * width * sizeof(double);
    const size_t shared_bytes = panel_bytes <= kPanelSharedBytes ? panel_bytes : 0;
    cutlass_panel_kernel<<<1, kThreads, shared_bytes, stream>>>(
        work_data, tau_data + tau_offset, gram_data + gram_offset,
        n, offset, width, kPanelColumns);
    // Build the WY factor H0 ... Hk = I - V T V^T with W = V T^T.
    cutlass_wy_kernel<<<(span + threads - 1) / threads, threads, width * width * sizeof(double), stream>>>(
        gram_data + gram_offset, kPanelColumns, tau_data + tau_offset,
        work_data + work_offset, n, update_data, span, width, span);
    if (span > width) {
      auto trailing = work.slice(0, offset + width).slice(1, offset);
      // Apply the current panel's reflectors to the trailing columns.
      apply_panel<true, false>(trailing, work_data + work_offset, n, update_data, span, width, stream);
    }
  }
  // Replay the panels from the last to the first. Earlier columns of
  // each identity tile have no overlap with the current reflectors.
  auto q_transpose = at::eye(n, matrix.options());
  for (int panel = panel_count - 1; panel >= 0; --panel) {
    const int offset = panel * kPanelColumns;
    const int width = std::min(n - offset, kPanelColumns);
    const int span = n - offset;
    const int64_t work_offset = static_cast<int64_t>(offset) * n + offset;
    const int64_t tau_offset = static_cast<int64_t>(panel) * kPanelColumns;
    const int64_t gram_offset = static_cast<int64_t>(panel) * kPanelColumns * kPanelColumns;
    cutlass_wy_kernel<<<(span + threads - 1) / threads, threads, width * width * sizeof(double), stream>>>(
        gram_data + gram_offset, kPanelColumns, tau_data + tau_offset,
        work_data + work_offset, n, update_data, span, width, span);
    auto q_tile = q_transpose.slice(0, offset).slice(1, offset);
    // Replay applies the stored W (explicit) with V (the implicit lower
    // triangle of work), the opposite of the trailing-column update above.
    apply_panel<false, true>(q_tile, update_data, span, work_data + work_offset, n, width, stream);
  }
  constexpr int tile = 16;
  const dim3 transpose_grid((n + tile - 1) / tile, (n + tile - 1) / tile);
  cutlass_transpose_triu_kernel<<<transpose_grid, dim3(tile, tile), 0, stream>>>(work_data, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q_transpose.transpose(0, 1), work};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m, pybind11::mod_gil_not_used()) {
  m.def("qr", &qr, "Compact Householder QR", pybind11::arg("matrix"),
        pybind11::arg("complete") = false);
  m.def("qr_blocked", &qr_blocked, "Reduced blocked FP64 Householder QR");
}
