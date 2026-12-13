// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

namespace {

constexpr int kThreads = 128;

// One block solves a column tile from one system. Each thread owns a complete
// RHS, so substitution takes place in registers after one cooperative load of
// the factor. The interleaved layout is a view of row-major Cholesky storage.
// Its adjacent RHS rows are transposed through shared memory for coalescing.
template <int Rows, bool Upper, bool Interleaved>
__global__ void solve_tile(const double* __restrict__ factor,
                           const double* __restrict__ rhs,
                           double* __restrict__ output,
                           int width, int batch, int64_t factor_batch_stride,
                           int64_t factor_row_stride, int64_t factor_col_stride,
                           bool unitriangular) {
  __shared__ double triangle[Rows][Rows];
  __shared__ double reciprocal[Rows];
  __shared__ double tile[Interleaved ? Rows : 1][Interleaved ? kThreads + 1 : 1];

  const int system = blockIdx.x;
  const int column_start = blockIdx.y * kThreads;
  const int lane = threadIdx.x;
  const double* matrix = factor + system * factor_batch_stride;
  for (int index = lane; index < Rows * Rows; index += kThreads) {
    const int row = index / Rows;
    const int col = index % Rows;
    if (row == col) {
      const double diagonal = unitriangular ? 1.0 :
          matrix[row * factor_row_stride + col * factor_col_stride];
      triangle[row][col] = diagonal;
      reciprocal[row] = 1.0 / diagonal;
    } else if (Upper ? row < col : row > col) {
      triangle[row][col] = matrix[row * factor_row_stride + col * factor_col_stride];
    }
  }

  if constexpr (Interleaved) {
    for (int index = lane; index < Rows * kThreads; index += kThreads) {
      const int column = column_start + index / Rows;
      const int row = index % Rows;
      if (column < width) {
        tile[row][index / Rows] = rhs[(column * batch + system) * Rows + row];
      }
    }
  }
  __syncthreads();

  const int column = column_start + lane;
  if (column < width) {
    double values[Rows];
    #pragma unroll
    for (int step = 0; step < Rows; ++step) {
      const int row = Upper ? Rows - 1 - step : step;
      double result = Interleaved ? tile[row][lane] : rhs[(system * Rows + row) * width + column];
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
      if constexpr (Interleaved) {
        tile[row][lane] = values[row];
      } else {
        output[(system * Rows + row) * width + column] = values[row];
      }
    }
  }

  if constexpr (Interleaved) {
    __syncthreads();
    for (int index = lane; index < Rows * kThreads; index += kThreads) {
      const int column = column_start + index / Rows;
      const int row = index % Rows;
      if (column < width) {
        output[(column * batch + system) * Rows + row] = tile[row][index / Rows];
      }
    }
  }
}

template <int Rows, bool Upper>
void launch(const torch::Tensor& factor, const torch::Tensor& rhs,
            torch::Tensor& output, bool unitriangular, bool interleaved) {
  const int batch = factor.size(0);
  const int width = rhs.size(-1);
  const dim3 grid(batch, (width + kThreads - 1) / kThreads);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto kernel = interleaved ? solve_tile<Rows, Upper, true> : solve_tile<Rows, Upper, false>;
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
              width >= 512 && width <= 4096 && factor.size(0) * rows == width,
              "expected 8 or 16 factor rows and batch × rows = RHS width within [512, 4096]");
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

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module, pybind11::mod_gil_not_used()) {
  module.def("solve_triangular", &solve_triangular, "Batched FP64 triangular solve");
}
