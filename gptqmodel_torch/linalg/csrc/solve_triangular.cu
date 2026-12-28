// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <limits>
#include <type_traits>

namespace {

constexpr int kThreads = 128;

// One block solves a column tile from one system. Each thread owns a complete
// RHS, so substitution takes place in registers after one cooperative load of
// the factor. The interleaved layout is a view of row-major Cholesky storage.
// Its adjacent RHS rows are transposed through shared memory for coalescing.
template <int Rows, bool Upper, bool Interleaved, bool Feedback = false, bool ColumnFirst = false>
__global__ void cutlass_solve_tile(const double* __restrict__ factor,
                           const double* __restrict__ rhs,
                           std::conditional_t<Feedback, float, double>* __restrict__ output,
                           int width, int batch, int64_t factor_batch_stride,
                           int64_t factor_row_stride, int64_t factor_col_stride,
                           bool unitriangular) {
  __shared__ double triangle[Rows][Rows];
  __shared__ double reciprocal[Rows];
  __shared__ double tile[Interleaved || Feedback ? Rows : 1][Interleaved || Feedback ? kThreads + 1 : 1];

  // Contiguous RHS views walk column tiles fastest so consecutive blocks
  // stream through one system instead of jumping by a power-of-two system
  // stride on large widths. Interleaved RHS views keep systems adjacent.
  const int system = ColumnFirst ? blockIdx.y : blockIdx.x;
  const int column_start = (ColumnFirst ? blockIdx.x : blockIdx.y) * kThreads;
  const int lane = threadIdx.x;
  const int diagonal_start = system * Rows;
  const int diagonal_end = diagonal_start + Rows;
  bool invalid_factor = false;
  const double* matrix = factor + system * factor_batch_stride;
  for (int index = lane; index < Rows * Rows; index += kThreads) {
    const int row = index / Rows;
    const int col = index % Rows;
    if (row == col) {
      const double diagonal = unitriangular ? 1.0 :
          matrix[row * factor_row_stride + col * factor_col_stride];
      triangle[row][col] = diagonal;
      reciprocal[row] = 1.0 / diagonal;
      if constexpr (Feedback) {
        invalid_factor |= diagonal == 0.0 || !isfinite(diagonal);
      }
    } else if (Upper ? row < col : row > col) {
      const double coefficient = matrix[row * factor_row_stride + col * factor_col_stride];
      triangle[row][col] = coefficient;
      if constexpr (Feedback) {
        invalid_factor |= !isfinite(coefficient);
      }
    }
  }

  if constexpr (Interleaved) {
    for (int index = lane; index < Rows * kThreads; index += kThreads) {
      const int column = column_start + index / Rows;
      const int row = index % Rows;
      if (column < width && (!Feedback || column >= diagonal_end)) {
        tile[row][index / Rows] = rhs[(column * batch + system) * Rows + row];
      }
    }
  }
  bool finite_factor = true;
  if constexpr (Feedback) {
    finite_factor = !__syncthreads_or(invalid_factor);
  } else {
    __syncthreads();
  }

  const int column = column_start + lane;
  // Cholesky supplies structural zeros above the selected diagonal tile.
  // Preserve propagation from an invalid diagonal block even on those zeros.
  const bool active = !Feedback || column >= diagonal_end ||
      (column < diagonal_start && !finite_factor);
  if (column < width && active) {
    double values[Rows];
    #pragma unroll
    for (int step = 0; step < Rows; ++step) {
      const int row = Upper ? Rows - 1 - step : step;
      double result = Feedback && column < diagonal_end ? 0.0 :
          (Interleaved ? tile[row][lane] : rhs[(system * Rows + row) * width + column]);
      #pragma unroll
      for (int prev = 0; prev < step; ++prev) {
        const int solved = Upper ? Rows - 1 - prev : prev;
        result = fma(-triangle[row][solved], values[solved], result);
      }
      const double inv = reciprocal[row];
      const bool regular_divisor = isfinite(inv) && fabs(inv) >= 0x1.0p-1022;
      values[row] = regular_divisor ? result * inv : result / triangle[row][row];
    }
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
      if constexpr (Interleaved || Feedback) {
        tile[row][lane] = values[row];
      } else {
        output[(system * Rows + row) * width + column] = values[row];
      }
    }
  }

  if constexpr (Interleaved || Feedback) {
    __syncthreads();
    for (int index = lane; index < Rows * kThreads; index += kThreads) {
      const int column = column_start + index / Rows;
      const int row = index % Rows;
      if (column < width) {
        if constexpr (Feedback) {
          const bool zero = column < diagonal_end && (finite_factor || column >= diagonal_start);
          output[(column * batch + system) * Rows + row] =
              zero ? 0.0f : static_cast<float>(tile[row][index / Rows]);
        } else {
          output[(column * batch + system) * Rows + row] = tile[row][index / Rows];
        }
      }
    }
  }
}

template <int Rows, bool Upper>
void launch(const torch::Tensor& factor, const torch::Tensor& rhs,
            torch::Tensor& output, bool unitriangular, bool interleaved) {
  const int batch = factor.size(0);
  const int width = rhs.size(-1);
  const int tiles = (width + kThreads - 1) / kThreads;
  const dim3 grid = interleaved ? dim3(batch, tiles) : dim3(tiles, batch);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto kernel = interleaved ? cutlass_solve_tile<Rows, Upper, true, false, false>
                                  : cutlass_solve_tile<Rows, Upper, false, false, true>;
  kernel<<<grid, kThreads, 0, stream>>>(
      factor.data_ptr<double>(), rhs.data_ptr<double>(), output.data_ptr<double>(), width, batch,
      factor.stride(0), factor.stride(1), factor.stride(2), unitriangular);
}

torch::Tensor solve_triangular(const torch::Tensor& factor, const torch::Tensor& rhs,
                               bool upper, bool unitriangular) {
  TORCH_CHECK(factor.is_cuda() && rhs.device() == factor.device() &&
              factor.scalar_type() == torch::kFloat64 && rhs.scalar_type() == torch::kFloat64,
              "expected two FP64 tensors on the same CUDA/HIP device");
  TORCH_CHECK(factor.layout() == torch::kStrided && rhs.layout() == torch::kStrided &&
              !factor.is_neg() && !rhs.is_neg(), "expected strided operands without negative views");
  TORCH_CHECK(factor.dim() == 3 && rhs.dim() == 3 && factor.size(0) == rhs.size(0),
              "expected equally batched 3-D operands");
  const auto rows = factor.size(-1);
  const auto width = rhs.size(-1);
  TORCH_CHECK((rows == 8 || rows == 16) && factor.size(-2) == rows && rhs.size(-2) == rows &&
              width >= 256 && width <= 12288 && factor.size(0) * rows == width,
              "expected 8 or 16 factor rows and batch × rows = RHS width within [256, 12288]");
  const bool interleaved = rhs.stride(0) == rows && rhs.stride(1) == 1 && rhs.stride(2) == width;
  TORCH_CHECK(interleaved || rhs.is_contiguous(), "expected contiguous or interleaved right-hand sides");
  const c10::cuda::CUDAGuard guard(factor.device());
  auto output = torch::empty_strided(rhs.sizes(), rhs.strides(), rhs.options());
  if (rows == 8) {
    if (upper) {
      launch<8, true>(factor, rhs, output, unitriangular, interleaved);
    } else {
      launch<8, false>(factor, rhs, output, unitriangular, interleaved);
    }
  } else if (upper) {
    launch<16, true>(factor, rhs, output, unitriangular, interleaved);
  } else {
    launch<16, false>(factor, rhs, output, unitriangular, interleaved);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

// Quantizer feedback often takes a diagonal view of a larger factor and a
// transposed RHS. Read both layouts directly and keep substitution in FP32
// or FP64 registers. Store the solution row-major so the quantizer's
// transposed result uses the same GEMM operand layout as the general solve.
template <typename T, int Capacity, bool Upper, bool Exact, int Threads, bool StageRhs>
__global__ void cutlass_solve_matrix_columns(
    const T* __restrict__ factor, const T* __restrict__ rhs, T* __restrict__ output,
    int order, int width, int64_t factor_row_stride, int64_t factor_col_stride,
    int64_t rhs_row_stride, int64_t rhs_col_stride, bool column_major, bool unitriangular) {
  constexpr int threads = Threads;
  const int rows = Exact ? Capacity : order;
  __shared__ T triangle[Capacity][Capacity];
  __shared__ T reciprocal[Capacity];
  extern __shared__ __align__(16) unsigned char shared_rhs[];
  auto* tile = reinterpret_cast<T (*)[threads + 1]>(shared_rhs);

  const int lane = threadIdx.x;
  const int start = blockIdx.x * threads;
  for (int i = lane; i < Capacity * Capacity; i += threads) {
    const int row = i / Capacity;
    const int column = i % Capacity;
    if (row >= rows || column >= rows) continue;
    if (row == column) {
      const T value = unitriangular ? T(1) : factor[row * factor_row_stride + column * factor_col_stride];
      triangle[row][column] = value;
      const T inverse = T(1) / value;
      // The zero sentinel keeps exceptional divisors on the exact divide
      // path and lets every RHS share the same per-row decision.
      reciprocal[row] = isfinite(inverse) && fabs(inverse) >= std::numeric_limits<T>::min() ? inverse : T(0);
    } else if (Upper ? row < column : row > column) {
      triangle[row][column] = factor[row * factor_row_stride + column * factor_col_stride];
    }
  }
  if (StageRhs && column_major) {
    for (int i = lane; i < threads * rows; i += threads) {
      const int column = i / rows;
      if (start + column < width) {
        const int row = i % rows;
        tile[row][column] = rhs[(start + column) * rhs_col_stride + row];
      }
    }
  }
  __syncthreads();

  const int column = start + lane;
  if (column < width) {
    T solved[Capacity];
    #pragma unroll
    for (int step = 0; step < Capacity; ++step) {
      if (step >= rows) {
        break;
      }
      const int row = Upper ? rows - 1 - step : step;
      T sum = 0;
      #pragma unroll
      for (int index = 0; index < step; ++index) {
        // Upper solves accumulate in descending column order, matching the
        // warp kernel and the fused NFX solve bit for bit.
        const int pivot = Upper ? rows - 1 - index : index;
        sum = fma(triangle[row][pivot], solved[index], sum);
      }
      const T value = column_major ? (StageRhs ? tile[row][lane] : rhs[column * rhs_col_stride + row])
                                  : rhs[row * rhs_row_stride + column];
      const T residual = value - sum;
      const T inverse = reciprocal[row];
      solved[step] = inverse != T(0) ? residual * inverse : residual / triangle[row][row];
      output[row * width + column] = solved[step];
    }
  }
}

template <typename T, int Capacity, int Threads, bool StageRhs = true>
void launch_matrix(const torch::Tensor& factor, const torch::Tensor& rhs,
                   torch::Tensor& output, bool upper, bool unitriangular, bool column_major) {
  constexpr int threads = Threads;
  const int rows = rhs.size(0);
  const int width = rhs.size(1);
  const size_t shared = StageRhs && column_major ? rows * (threads + 1) * sizeof(T) : 0;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto kernel = rows == Capacity
      ? (upper ? cutlass_solve_matrix_columns<T, Capacity, true, true, Threads, StageRhs>
               : cutlass_solve_matrix_columns<T, Capacity, false, true, Threads, StageRhs>)
      : (upper ? cutlass_solve_matrix_columns<T, Capacity, true, false, Threads, StageRhs>
               : cutlass_solve_matrix_columns<T, Capacity, false, false, Threads, StageRhs>);
  kernel<<<(width + threads - 1) / threads, threads, shared, stream>>>(
      factor.const_data_ptr<T>(), rhs.const_data_ptr<T>(), output.mutable_data_ptr<T>(),
      rows, width, factor.stride(0), factor.stride(1), rhs.stride(0), rhs.stride(1), column_major, unitriangular);
}

template <typename T, bool Upper>
__global__ void cutlass_solve_rhs_warp(const T* factor, const T* rhs, T* output,
                               int rows, int width, int64_t factor_row_stride, int64_t factor_col_stride,
                               int64_t rhs_row_stride, int64_t rhs_col_stride, bool unitriangular) {
  constexpr int lanes = 32;
  __shared__ T coefficients[lanes][lanes + 1];
  __shared__ T reciprocal[lanes];
  const int lane = threadIdx.x % lanes;
  const int column = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
  for (int i = threadIdx.x; i < rows * lanes; i += blockDim.x) {
    const int row = i / lanes;
    const int k = i % lanes;
    if (k == row) {
      const T diagonal = unitriangular ? T(1) : factor[row * factor_row_stride + k * factor_col_stride];
      coefficients[row][row] = diagonal;
      const T inverse = T(1) / diagonal;
      reciprocal[row] = isfinite(inverse) && fabs(inverse) >= std::numeric_limits<T>::min() ? inverse : T(0);
    } else if (k < rows && (Upper ? row < k : row > k)) {
      coefficients[row][k] = factor[row * factor_row_stride + k * factor_col_stride];
    }
  }
  __syncthreads();
  if (column >= width) return;
  const T value = lane < rows ? rhs[lane * rhs_row_stride + column * rhs_col_stride] : T(0);
  // A warp owns one RHS. Each lane retains one row's dot product and
  // broadcasts its solved value when that row becomes the pivot.
  // Upper pivots are visited in descending column order; the tiled and NFX
  // kernels use the same order so every compiled path agrees bit for bit.
  T sum = 0;
  for (int step = 0; step < rows; ++step) {
    const int k = Upper ? rows - 1 - step : step;
    T pivot = 0;
    if (lane == k) {
      const T inverse = reciprocal[lane];
      const T residual = value - sum;
      pivot = inverse != T(0) ? residual * inverse : residual / coefficients[lane][lane];
      output[lane * width + column] = pivot;
    }
#ifdef USE_ROCM
    pivot = __shfl(pivot, k, lanes);
#else
    pivot = __shfl_sync(0xffffffff, pivot, k, lanes);
#endif
    if (lane < rows && (Upper ? lane < k : lane > k)) {
      sum = fma(coefficients[lane][k], pivot, sum);
    }
  }
}

template <typename T, int Capacity>
void launch_matrix_tiles(const torch::Tensor& factor, const torch::Tensor& rhs, torch::Tensor& output,
                         bool upper, bool unitriangular, bool column_major) {
  constexpr bool fp32 = std::is_same_v<T, float>;
#ifdef USE_ROCM
  constexpr bool hip = true;
#else
  constexpr bool hip = false;
#endif
  const auto rows = rhs.size(0);
  const auto width = rhs.size(1);
  if (column_major && width > 32 && (!fp32 || rows <= 20 || hip) && rows >= 4) {
    launch_matrix<T, Capacity, 64, false>(factor, rhs, output, upper, unitriangular, column_major);
  } else if (rows > 16 && (fp32 || hip)) {
    launch_matrix<T, Capacity, 128>(factor, rhs, output, upper, unitriangular, column_major);
  } else {
    launch_matrix<T, Capacity, 64>(factor, rhs, output, upper, unitriangular, column_major);
  }
}

torch::Tensor solve_matrix(const torch::Tensor& factor, const torch::Tensor& rhs,
                           bool upper, bool unitriangular) {
  TORCH_CHECK(factor.is_cuda() && rhs.device() == factor.device() &&
              (factor.scalar_type() == torch::kFloat32 || factor.scalar_type() == torch::kFloat64) &&
              rhs.scalar_type() == factor.scalar_type(),
              "expected matching FP32 or FP64 tensors on one CUDA/HIP device");
  TORCH_CHECK(factor.layout() == torch::kStrided && rhs.layout() == torch::kStrided &&
              !factor.is_neg() && !rhs.is_neg() && factor.dim() == 2 && rhs.dim() == 2,
              "expected strided matrices without negative views");
  const auto rows = rhs.size(0);
  const auto width = rhs.size(1);
  TORCH_CHECK(rows > 0 && rows <= 32 && width > 0 && width <= 16384 &&
              factor.size(0) == rows && factor.size(1) == rows, "unsupported triangular solve dimensions");
  const bool column_major = !rhs.is_contiguous() && rhs.stride(1) != 1;
  TORCH_CHECK(!column_major || rhs.stride(0) == 1, "expected unit stride along one RHS dimension");
  const c10::cuda::CUDAGuard guard(factor.device());
  auto output = torch::empty(rhs.sizes(), rhs.options());
  AT_DISPATCH_FLOATING_TYPES(factor.scalar_type(), "triangular_solve_matrix", [&] {
    constexpr bool fp32 = std::is_same_v<scalar_t, float>;
#ifdef USE_ROCM
    constexpr int warp_width_limit = fp32 ? 768 : 128;
    constexpr int threads = 128;
#else
    constexpr int warp_width_limit = fp32 ? 768 : 256;
    constexpr int threads = fp32 ? 128 : 64;
#endif
    if (rows >= 20 && width <= warp_width_limit) {
      const int columns = threads / 32;
      const auto kernel = upper ? cutlass_solve_rhs_warp<scalar_t, true> : cutlass_solve_rhs_warp<scalar_t, false>;
      kernel<<<(width + columns - 1) / columns, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
          factor.const_data_ptr<scalar_t>(), rhs.const_data_ptr<scalar_t>(), output.mutable_data_ptr<scalar_t>(),
          rows, width, factor.stride(0), factor.stride(1), rhs.stride(0), rhs.stride(1), unitriangular);
    } else if (rows <= 8) {
      launch_matrix_tiles<scalar_t, 8>(factor, rhs, output, upper, unitriangular, column_major);
    } else if (rows <= 16) {
      launch_matrix_tiles<scalar_t, 16>(factor, rhs, output, upper, unitriangular, column_major);
    } else if (rows <= 24) {
      launch_matrix_tiles<scalar_t, 24>(factor, rhs, output, upper, unitriangular, column_major);
    } else if (rows <= 28) {
      launch_matrix_tiles<scalar_t, 28>(factor, rhs, output, upper, unitriangular, column_major);
    } else {
      launch_matrix_tiles<scalar_t, 32>(factor, rhs, output, upper, unitriangular, column_major);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

template <int Rows>
void launch_feedback(const torch::Tensor& factor, torch::Tensor& output) {
  const int width = factor.size(0);
  const int batch = width / Rows;
  const auto row_stride = factor.stride(0);
  const auto col_stride = factor.stride(1);
  const auto kernel = factor.is_contiguous() ? cutlass_solve_tile<Rows, true, true, true> :
      cutlass_solve_tile<Rows, true, false, true>;
  const dim3 grid(batch, (width + kThreads - 1) / kThreads);
  const auto stream = at::cuda::getCurrentCUDAStream();
  kernel<<<grid, kThreads, 0, stream>>>(
      factor.data_ptr<double>(), factor.data_ptr<double>(), output.data_ptr<float>(), width, batch,
      Rows * (row_stride + col_stride), col_stride, row_stride, false);
}

torch::Tensor cptc_feedback(const torch::Tensor& factor, int64_t rows) {
  TORCH_CHECK(factor.is_cuda() && factor.scalar_type() == torch::kFloat64 &&
              factor.layout() == torch::kStrided && !factor.is_neg() && factor.dim() == 2,
              "expected a strided CUDA/HIP FP64 lower Cholesky factor");
  const int64_t width = factor.size(0);
  TORCH_CHECK((rows == 8 || rows == 16) && factor.size(1) == width &&
              width >= 256 && width <= 12288 && width % rows == 0,
              "expected a square factor of width 256 through 12288, divisible by 8 or 16");
  TORCH_CHECK(factor.is_contiguous() || factor.transpose(0, 1).is_contiguous(),
              "expected a contiguous or column-major factor");
  const c10::cuda::CUDAGuard guard(factor.device());
  auto output = torch::empty({width, width}, factor.options().dtype(torch::kFloat32));
  if (rows == 8) {
    launch_feedback<8>(factor, output);
  } else {
    launch_feedback<16>(factor, output);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module, pybind11::mod_gil_not_used()) {
  module.def("solve_triangular", &solve_triangular, "Batched FP64 triangular solve");
  module.def("solve_matrix", &solve_matrix, "Strided small FP32/FP64 triangular systems");
  module.def("cptc_feedback", &cptc_feedback, "FP32 CPTC feedback from an FP64 Cholesky factor");
}
