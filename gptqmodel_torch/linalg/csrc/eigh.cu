// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

namespace {

constexpr int kMaxRows = 48;
constexpr int kMaxBatch = 32768;
constexpr int kMaxRankFourBatch = 256;
constexpr int kMaxRankFourOrderedBatch = 64;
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

__device__ __forceinline__ bool needs_rotation(double pivot, double app, double aqq) {
  const double large_diagonal = fmax(fabs(app), fabs(aqq));
  const double small_diagonal = fmin(fabs(app), fabs(aqq));
  const double cutoff = kPivotEpsilon * large_diagonal;
  // Divide the correction estimate before multiplying to keep it finite.
  return pivot > cutoff || (pivot > 0.0 && small_diagonal < cutoff &&
         (pivot / large_diagonal) * pivot > kPivotEpsilon * small_diagonal);
}

// One CTA diagonalizes one matrix with a round-robin Jacobi schedule. Each
// pair of disjoint rotations owns a 2x2 tile and updates it with J_i^T A J_j.
// Mirroring the tile preserves exact working symmetry between rounds.
template <typename T, int Capacity, int Threads, bool Compact>
__global__ void symmetric_eigh(
    const T* __restrict__ input,
    int64_t batch_stride,
    int64_t outer_batch_stride,
    int inner_batch,
    int64_t row_stride,
    int64_t col_stride,
    bool lower,
    int rows,
    T* __restrict__ values,
    T* __restrict__ vectors,
    int* __restrict__ status) {
  constexpr int stride = Capacity + 1;
  __shared__ double matrix[Capacity * stride];
  // Store each eigenvector contiguously for lane-parallel rotations.
  __shared__ double basis[Capacity * stride];
  __shared__ Rotation rotations[Capacity / 2];
  __shared__ int permutation[Capacity];

  const int lane = threadIdx.x;
  const int system = blockIdx.x;
  if (inner_batch == 0) {
    input += system * batch_stride;
  } else {
    input += (system / inner_batch) * outer_batch_stride + (system % inner_batch) * batch_stride;
  }
  values += system * rows;
  vectors += system * rows * rows;
  status += system;
  const int padded = rows + (rows % 2);
  const int pairs = padded / 2;
  const int rounds = padded - 1;
  constexpr int max_pairs = Capacity / 2;
  constexpr int max_tiles = Compact ? max_pairs * (max_pairs - 1) / 2 : max_pairs * max_pairs;
  constexpr int tiles_per_lane = (max_tiles + Threads - 1) / Threads;
  const int tiles = Compact ? pairs * (pairs - 1) / 2 : pairs * pairs;
  int left_pair[tiles_per_lane];
  int right_pair[tiles_per_lane];
  #pragma unroll
  for (int slot = 0; slot < tiles_per_lane; ++slot) {
    const int entry = lane + slot * Threads;
    if constexpr (Compact) {
      const int right = static_cast<int>((1.0f + sqrtf(1.0f + 8.0f * entry)) * 0.5f);
      left_pair[slot] = entry - right * (right - 1) / 2;
      right_pair[slot] = right;
    } else {
      left_pair[slot] = entry / pairs;
      right_pair[slot] = entry % pairs;
    }
  }
  constexpr int basis_slots = (Capacity * max_pairs + Threads - 1) / Threads;
  int basis_offset[basis_slots];
  int basis_pair[basis_slots];
  #pragma unroll
  for (int slot = 0; slot < basis_slots; ++slot) {
    const int entry = lane + slot * Threads;
    basis_offset[slot] = entry % rows;
    basis_pair[slot] = entry / rows;
  }
  constexpr int scan_slots = (Capacity * (Capacity - 1) / 2 + Threads - 1) / Threads;
  int scan_row[scan_slots];
  int scan_col[scan_slots];
  if constexpr (Capacity > 8) {
    #pragma unroll
    for (int slot = 0; slot < scan_slots; ++slot) {
      const int entry = lane + slot * Threads;
      const int row = static_cast<int>((1.0f + sqrtf(1.0f + 8.0f * entry)) * 0.5f);
      scan_row[slot] = row;
      scan_col[slot] = entry - row * (row - 1) / 2;
    }
  }

  bool invalid = false;
  bool off_diagonal = false;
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
      off_diagonal |= row != col && value != 0.0;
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

  bool converged = !__syncthreads_or(off_diagonal);
  for (int sweep = 0; sweep < kMaxSweeps && !converged; ++sweep) {
    bool rotated = false;
    for (int round = 0; round < rounds; ++round) {
      bool active = false;
      if (lane < pairs) {
        const int left = round + lane;
        const int right = round + rounds - lane;
        const int p = left < rounds ? left : left - rounds;
        const int q = lane == 0 ? rounds : right < rounds ? right : right - rounds;
        const int pp = p * stride + p;
        const int qq = q * stride + q;
        const int pq = p * stride + q;
        const double app = matrix[pp];
        const double aqq = matrix[qq];
        const double apq = matrix[pq];
        const double pivot = fabs(apq);
        Rotation j{p, q, 1.0, 0.0};
        if (needs_rotation(pivot, app, aqq)) {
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
          matrix[pp] = fma(-tangent, apq, app);
          matrix[qq] = fma(tangent, apq, aqq);
          matrix[pq] = 0.0;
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
        const int entry = lane + slot * Threads;
        if (entry >= tiles) {
          continue;
        }
        const int left = left_pair[slot];
        const int right = right_pair[slot];
        if (!Compact && left >= right) {
          continue;
        }
        const Rotation i = rotations[left];
        const Rotation j = rotations[right];
        if (i.sine == 0.0 && j.sine == 0.0) {
          continue;
        }

        const int ipp = i.p * stride + j.p;
        const int ipq = i.p * stride + j.q;
        const int iqp = i.q * stride + j.p;
        const int iqq = i.q * stride + j.q;
        const double pp = matrix[ipp];
        const double pq = matrix[ipq];
        const double qp = matrix[iqp];
        const double qq = matrix[iqq];
        const double bp = first(pp, pq, j);
        const double bq = second(pp, pq, j);
        const double cp = first(qp, qq, j);
        const double cq = second(qp, qq, j);
        const double pp_next = first(bp, cp, i);
        const double pq_next = first(bq, cq, i);
        const double qp_next = second(bp, cp, i);
        const double qq_next = second(bq, cq, i);
        matrix[ipp] = pp_next;
        matrix[ipq] = pq_next;
        matrix[iqp] = qp_next;
        matrix[iqq] = qq_next;
        matrix[j.p * stride + i.p] = pp_next;
        matrix[j.q * stride + i.p] = pq_next;
        matrix[j.p * stride + i.q] = qp_next;
        matrix[j.q * stride + i.q] = qq_next;
      }

      #pragma unroll
      for (int slot = 0; slot < basis_slots; ++slot) {
        const int entry = lane + slot * Threads;
        if (entry >= rows * pairs) {
          continue;
        }
        const int offset = basis_offset[slot];
        const Rotation j = rotations[basis_pair[slot]];
        if (j.sine != 0.0) {
          const int p = offset + j.p * stride;
          const int q = offset + j.q * stride;
          const double x = basis[p];
          const double y = basis[q];
          basis[p] = first(x, y, j);
          basis[q] = second(x, y, j);
        }
      }
      __syncthreads();
    }

    if constexpr (Capacity > 8) {
      if (sweep + 1 < kMaxSweeps) {
        bool remaining = false;
        #pragma unroll
        for (int slot = 0; slot < scan_slots; ++slot) {
          const int row = scan_row[slot];
          const int col = scan_col[slot];
          if (row < rows) {
            const double pivot = fabs(matrix[row * stride + col]);
            remaining |= needs_rotation(pivot, matrix[row * stride + row],
                                        matrix[col * stride + col]);
          }
        }
        // Every pivot would be inactive in the next sweep. Preserve the
        // same cutoff while skipping all of that sweep's round barriers.
        converged = !__syncthreads_or(remaining);
        continue;
      }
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
    const int source_col = permutation[column];
    vectors[entry] = static_cast<T>(basis[source_col * stride + row]);
  }
  if (lane == 0) {
    *status = 0;
  }
}

template <typename T, int Capacity, int Threads, bool Compact = true>
void launch(const at::Tensor& matrix, bool lower, at::Tensor& values, at::Tensor& vectors, at::Tensor& status) {
  const bool rank_four = matrix.dim() == 4;
  symmetric_eigh<T, Capacity, Threads, Compact>
      <<<status.numel(), Threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      matrix.const_data_ptr<T>(), matrix.dim() >= 3 ? matrix.stride(-3) : 0,
      rank_four ? matrix.stride(-4) : 0, rank_four ? static_cast<int>(matrix.size(-3)) : 0,
      matrix.stride(-2), matrix.stride(-1), lower, static_cast<int>(matrix.size(-1)),
      values.mutable_data_ptr<T>(), vectors.mutable_data_ptr<T>(), status.mutable_data_ptr<int>());
}

std::tuple<at::Tensor, at::Tensor, bool> eigh(const at::Tensor& matrix, bool lower) {
  TORCH_CHECK(matrix.is_cuda() && matrix.layout() == at::kStrided && !matrix.is_neg(),
              "native eigh requires a strided CUDA or ROCm tensor with no lazy negation");
  TORCH_CHECK(matrix.scalar_type() == at::kFloat || matrix.scalar_type() == at::kDouble,
              "native eigh requires float32 or float64");
  TORCH_CHECK(matrix.dim() >= 2 && matrix.dim() <= 4,
              "native eigh requires a matrix or up to two batch dimensions");
  const bool rank_four = matrix.dim() == 4;
  const int64_t rows = matrix.size(-1);
  TORCH_CHECK(matrix.size(-2) == rows && rows >= 1 && rows <= kMaxRows,
              "unsupported native eigh dimensions");
  const int64_t batch = matrix.numel() / (rows * rows);
  const int max_batch = rank_four
      ? (rows <= 12 ? kMaxRankFourBatch : kMaxRankFourOrderedBatch)
      : kMaxBatch;
  TORCH_CHECK(batch >= 1 && batch <= max_batch, "unsupported native eigh batch size");
  TORCH_CHECK(!rank_four || (matrix.scalar_type() == at::kFloat && rows >= 2 && rows <= 32),
              "native rank-four eigh requires float32 matrices with order 2 through 32");

  const c10::cuda::CUDAGuard guard(matrix.device());
  auto values_shape = matrix.sizes().vec();
  values_shape.pop_back();
  auto values = at::empty(values_shape, matrix.options());

  // Each eigenvector is contiguous. Leading strides follow the flattened
  // system order while the tensor retains its original batch dimensions.
  auto vector_strides = values.strides().vec();
  for (auto& stride : vector_strides) {
    stride *= rows;
  }
  vector_strides.back() = 1;
  vector_strides.push_back(rows);
  auto vectors = at::empty_strided(matrix.sizes(), vector_strides, matrix.options());
  auto status = at::empty({batch}, matrix.options().dtype(at::kInt));

  AT_DISPATCH_FLOATING_TYPES(matrix.scalar_type(), "symmetric_eigh", [&] {
    if (rows <= 8) {
      launch<scalar_t, 8, 32>(matrix, lower, values, vectors, status);
#if defined(__HIP_PLATFORM_AMD__)
    } else if (rows <= 12) {
      launch<scalar_t, 16, 64, false>(matrix, lower, values, vectors, status);
    } else if (rows <= 16) {
      launch<scalar_t, 16, 128, false>(matrix, lower, values, vectors, status);
    } else if (rows <= 20) {
      launch<scalar_t, 32, 256, false>(matrix, lower, values, vectors, status);
#else
    } else if (rows <= 16) {
      launch<scalar_t, 16, 128>(matrix, lower, values, vectors, status);
#endif
    } else if (rows <= 32) {
      launch<scalar_t, 32, 256>(matrix, lower, values, vectors, status);
    } else {
      launch<scalar_t, 48, 256>(matrix, lower, values, vectors, status);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (batch == 1) {
    return {values, vectors, status.item<int>() != 0};
  }

  // Match checked Torch eigh's stream synchronization. Read the flags
  // directly into a host buffer without a device reduction.
  static thread_local std::vector<int> flags;
  flags.resize(batch);
  c10::cuda::memcpy_and_sync(flags.data(), status.const_data_ptr<int>(), batch * sizeof(int),
                            cudaMemcpyDeviceToHost, at::cuda::getCurrentCUDAStream());
  const bool failed = std::any_of(flags.begin(), flags.end(), [](int value) { return value != 0; });
  return {values, vectors, failed};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m, py::mod_gil_not_used()) {
  m.def("eigh", &eigh, py::arg("matrix"), py::arg("lower"), py::call_guard<py::gil_scoped_release>());
}
