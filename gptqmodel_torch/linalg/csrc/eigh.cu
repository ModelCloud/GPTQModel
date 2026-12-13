// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kMaxRows = 48;
constexpr int kMaxBatch = 64;
constexpr int kMaxSweeps = 24;
constexpr double kPivotEpsilon = 0x1p-53;

struct Rotation {
  int p;
  int q;
  double cosine;
  double sine;
};

__device__ __forceinline__ double first(double x, double y, Rotation j) {
  return fma(-j.sine, y, j.cosine * x);
}

__device__ __forceinline__ double second(double x, double y, Rotation j) {
  return fma(j.sine, x, j.cosine * y);
}

// One CTA diagonalizes one matrix with a round-robin Jacobi schedule. Each
// pair of disjoint rotations owns a 2x2 tile and updates it with J_i^T A J_j.
// Mirroring the tile preserves exact working symmetry between rounds.
template <typename T, int Capacity, bool Compact>
__global__ void symmetric_eigh(
    const T* __restrict__ input,
    int64_t batch_stride,
    int64_t row_stride,
    int64_t col_stride,
    bool lower,
    int rows,
    T* __restrict__ values,
    T* __restrict__ vectors,
    int* __restrict__ status) {
  constexpr int stride = Capacity + 1;
  __shared__ double matrix[Capacity * stride];
  __shared__ double basis[Capacity * stride];
  __shared__ Rotation rotations[Capacity / 2];
  __shared__ int permutation[Capacity];

  const int lane = threadIdx.x;
  const int system = blockIdx.x;
  input += system * batch_stride;
  values += system * rows;
  vectors += system * rows * rows;
  status += system;
  const int padded = rows + (rows % 2);
  const int pairs = padded / 2;
  const int rounds = padded - 1;
  constexpr int threads = Capacity * 4;
  constexpr int max_pairs = Capacity / 2;
  constexpr int max_tiles = Compact ? max_pairs * (max_pairs - 1) / 2 : max_pairs * max_pairs;
  constexpr int tiles_per_lane = (max_tiles + threads - 1) / threads;
  const int tiles = Compact ? pairs * (pairs - 1) / 2 : pairs * pairs;
  int left_pair[tiles_per_lane];
  int right_pair[tiles_per_lane];
  if constexpr (Compact) {
    #pragma unroll
    for (int slot = 0; slot < tiles_per_lane; ++slot) {
      const int entry = lane + slot * threads;
      const int right = static_cast<int>((1.0f + sqrtf(1.0f + 8.0f * entry)) * 0.5f);
      left_pair[slot] = entry - right * (right - 1) / 2;
      right_pair[slot] = right;
    }
  }

  bool invalid = false;
  for (int entry = lane; entry < padded * padded; entry += blockDim.x) {
    const int row = entry / padded;
    const int col = entry % padded;
    double value = 0.0;
    if (row < rows && col < rows) {
      const bool use_entry = lower ? row >= col : row <= col;
      const int input_row = use_entry ? row : col;
      const int input_col = use_entry ? col : row;
      value = static_cast<double>(input[input_row * row_stride + input_col * col_stride]);
      invalid |= !isfinite(value);
    }
    matrix[row * stride + col] = value;
    basis[row * stride + col] = row == col ? 1.0 : 0.0;
  }
  if (__syncthreads_or(invalid)) {
    if (lane == 0) {
      *status = 1;
    }
    return;
  }

  bool converged = false;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    bool rotated = false;
    for (int round = 0; round < rounds; ++round) {
      bool active = false;
      if (lane < pairs) {
        const int left = round + lane;
        const int right = round + rounds - lane;
        const int p = left < rounds ? left : left - rounds;
        const int q = lane == 0 ? rounds : right < rounds ? right : right - rounds;
        const double app = matrix[p * stride + p];
        const double aqq = matrix[q * stride + q];
        const double apq = matrix[p * stride + q];
        const double pivot = fabs(apq);
        const double large_diagonal = fmax(fabs(app), fabs(aqq));
        const double small_diagonal = fmin(fabs(app), fabs(aqq));
        const double cutoff = kPivotEpsilon * large_diagonal;
        // A globally small pivot can still shift the smaller eigenvalue by
        // pivot^2 / large_diagonal. Divide first to keep the estimate finite.
        // When the diagonals are comparable, the old cutoff already bounds it.
        const bool rotate = pivot > cutoff ||
                            (pivot > 0.0 && small_diagonal < cutoff &&
                             (pivot / large_diagonal) * pivot > kPivotEpsilon * small_diagonal);
        Rotation j{p, q, 1.0, 0.0};
        if (rotate) {
          double d = 0.5 * aqq - 0.5 * app;
          double b = apq;
          const double magnitude = fmax(fabs(d), pivot);
          // Only scale the angle calculation when squaring can underflow
          // or overflow. Keep small disconnected eigenvalues in the input scale.
          if (magnitude < 0x1p-450 || magnitude > 0x1p450) {
            d /= magnitude;
            b /= magnitude;
          }
          const double tangent = b / (d + copysign(sqrt(fma(d, d, b * b)), d));
          j.cosine = rsqrt(fma(tangent, tangent, 1.0));
          j.sine = tangent * j.cosine;
          matrix[p * stride + p] = fma(-tangent, apq, app);
          matrix[q * stride + q] = fma(tangent, apq, aqq);
          matrix[p * stride + q] = 0.0;
          matrix[q * stride + p] = 0.0;
          active = true;
        }
        rotations[lane] = j;
      }
      rotated |= active;
      if constexpr (Compact) {
        if (!__syncthreads_or(active)) {
          continue;
        }
      } else {
        __syncthreads();
      }

      // Each distinct pair of rotations owns one upper 2x2 tile.
      #pragma unroll
      for (int slot = 0; slot < tiles_per_lane; ++slot) {
        const int entry = lane + slot * threads;
        if (entry >= tiles) {
          continue;
        }
        const int left = Compact ? left_pair[slot] : entry / pairs;
        const int right = Compact ? right_pair[slot] : entry % pairs;
        if (!Compact && left >= right) {
          continue;
        }
        const Rotation i = rotations[left];
        const Rotation j = rotations[right];
        if (i.sine == 0.0 && j.sine == 0.0) {
          continue;
        }

        const double pp = matrix[i.p * stride + j.p];
        const double pq = matrix[i.p * stride + j.q];
        const double qp = matrix[i.q * stride + j.p];
        const double qq = matrix[i.q * stride + j.q];
        const double bp = first(pp, pq, j);
        const double bq = second(pp, pq, j);
        const double cp = first(qp, qq, j);
        const double cq = second(qp, qq, j);
        matrix[i.p * stride + j.p] = matrix[j.p * stride + i.p] = first(bp, cp, i);
        matrix[i.p * stride + j.q] = matrix[j.q * stride + i.p] = first(bq, cq, i);
        matrix[i.q * stride + j.p] = matrix[j.p * stride + i.q] = second(bp, cp, i);
        matrix[i.q * stride + j.q] = matrix[j.q * stride + i.q] = second(bq, cq, i);
      }

      for (int entry = lane; entry < rows * pairs; entry += blockDim.x) {
        const int offset = (entry / pairs) * stride;
        const Rotation j = rotations[entry % pairs];
        if (j.sine != 0.0) {
          const double x = basis[offset + j.p];
          const double y = basis[offset + j.q];
          basis[offset + j.p] = first(x, y, j);
          basis[offset + j.q] = second(x, y, j);
        }
      }
      __syncthreads();
    }

    if (!__syncthreads_or(rotated)) {
      converged = true;
      break;
    }
  }

  for (int entry = lane; entry < padded * padded; entry += blockDim.x) {
    invalid |= !isfinite(matrix[(entry / padded) * stride + entry % padded]);
  }
  if (__syncthreads_or(!converged || invalid)) {
    if (lane == 0) {
      *status = 1;
    }
    return;
  }

  if (lane < rows) {
    const double eigenvalue = matrix[lane * stride + lane];
    int rank = 0;
    for (int column = 0; column < rows; ++column) {
      const double other = matrix[column * stride + column];
      rank += other < eigenvalue || (other == eigenvalue && column < lane);
    }
    permutation[rank] = lane;
    values[rank] = static_cast<T>(eigenvalue);
  }
  __syncthreads();

  // Match torch's column-major eigenvector layout.
  for (int entry = lane; entry < rows * rows; entry += blockDim.x) {
    const int column = entry / rows;
    const int row = entry % rows;
    vectors[entry] = static_cast<T>(basis[row * stride + permutation[column]]);
  }
  if (lane == 0) {
    *status = 0;
  }
}

template <typename T, int Capacity, bool Compact = true>
void launch(const at::Tensor& matrix, bool lower, at::Tensor& values, at::Tensor& vectors, at::Tensor& status) {
  constexpr int threads = Capacity * 4;
  const bool batched = matrix.dim() == 3;
  const int batch = batched ? matrix.size(0) : 1;
  symmetric_eigh<T, Capacity, Compact><<<batch, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      matrix.const_data_ptr<T>(), batched ? matrix.stride(0) : 0, matrix.stride(-2), matrix.stride(-1),
      lower, static_cast<int>(matrix.size(-1)), values.mutable_data_ptr<T>(),
      vectors.mutable_data_ptr<T>(), status.mutable_data_ptr<int>());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> eigh(const at::Tensor& matrix, bool lower) {
  TORCH_CHECK(matrix.is_cuda() && matrix.layout() == at::kStrided && !matrix.is_neg(),
              "native eigh requires a strided CUDA or ROCm tensor with no lazy negation");
  TORCH_CHECK(matrix.scalar_type() == at::kFloat || matrix.scalar_type() == at::kDouble,
              "native eigh requires float32 or float64");
  TORCH_CHECK(matrix.dim() == 2 || matrix.dim() == 3,
              "native eigh requires a matrix or a one-dimensional batch");
  const bool batched = matrix.dim() == 3;
  const int64_t rows = matrix.size(-1);
  const int64_t batch = batched ? matrix.size(0) : 1;
  TORCH_CHECK(matrix.size(-2) == rows && rows >= 1 && rows <= kMaxRows &&
              batch >= 1 && batch <= kMaxBatch, "unsupported native eigh dimensions");

  const c10::cuda::CUDAGuard guard(matrix.device());
  auto values = batched ? at::empty({batch, rows}, matrix.options()) :
      at::empty({rows}, matrix.options());
  auto vectors = batched ? at::empty_strided({batch, rows, rows}, {rows * rows, 1, rows}, matrix.options()) :
      at::empty_strided({rows, rows}, {1, rows}, matrix.options());
  auto status = batched ? at::empty({batch}, matrix.options().dtype(at::kInt)) :
      at::empty({}, matrix.options().dtype(at::kInt));

  AT_DISPATCH_FLOATING_TYPES(matrix.scalar_type(), "symmetric_eigh", [&] {
#if defined(__HIP_PLATFORM_AMD__)
    if (rows >= 9 && rows <= 20) {
      if (rows <= 16) {
        launch<scalar_t, 16, false>(matrix, lower, values, vectors, status);
      } else {
        launch<scalar_t, 32, false>(matrix, lower, values, vectors, status);
      }
      return;
    }
#endif
    if (rows <= 8) {
      launch<scalar_t, 8>(matrix, lower, values, vectors, status);
    } else if (rows <= 16) {
      launch<scalar_t, 16>(matrix, lower, values, vectors, status);
    } else if (rows <= 32) {
      launch<scalar_t, 32>(matrix, lower, values, vectors, status);
    } else {
      launch<scalar_t, 48>(matrix, lower, values, vectors, status);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return {values, vectors, status};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m, py::mod_gil_not_used()) {
  m.def("eigh", &eigh, py::call_guard<py::gil_scoped_release>());
}
