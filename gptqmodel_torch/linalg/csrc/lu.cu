// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <limits>
#include <tuple>

namespace {

constexpr int kThreads = 128;
constexpr int kMaxRows = 64;
constexpr int kMaxRhs = 64;
constexpr int kMaxBatch = 32768;

template <int Width = 32, typename T>
__device__ T shuffle(T value, int lane, unsigned mask = 0xffffffffu) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl(value, lane, Width);
#else
    return __shfl_sync(mask, value, lane, Width);
#endif
}

template <int Width = 32, typename T>
__device__ T shuffle_down(T value, int offset, unsigned mask = 0xffffffffu) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_down(value, offset, Width);
#else
    return __shfl_down_sync(mask, value, offset, Width);
#endif
}

// A subgroup solves one system with one RHS. Each lane keeps a matrix row in
// registers. Logical row swaps update the pivot order without moving the row.
template <typename scalar_t, int Rows, int Group = 32>
__global__ void cutlass_lu_vector_kernel(
    const scalar_t* matrix, const scalar_t* rhs, scalar_t* solution, int* info,
    int n, int batch, int64_t matrix_batch_stride, int64_t matrix_row_stride,
    int64_t matrix_col_stride) {
    const int lane = threadIdx.x % Group;
    const int system = blockIdx.x * (blockDim.x / Group) + threadIdx.x / Group;
    const unsigned mask = (0xffffffffu >> (32 - Group)) << (threadIdx.x % 32 / Group * Group);
    if (system >= batch) return;
    matrix += system * matrix_batch_stride;
    rhs += static_cast<int64_t>(system) * n;
    solution += static_cast<int64_t>(system) * n;

    int order = lane;
    int pivot_lane_at_order = 0;
    int first_singular = 0;
    scalar_t row[Rows];
    scalar_t value = lane < n ? rhs[lane] : scalar_t(0);
#pragma unroll
    for (int col = 0; col < Rows; ++col) {
        row[col] = lane < n && col < n ? matrix[lane * matrix_row_stride + col * matrix_col_stride]
                                       : scalar_t(lane == col);
    }

#pragma unroll
    for (int k = 0; k < Rows; ++k) {
        if (k >= n) break;
        // Pack the logical order and physical lane into the reduction key.
        // The lower logical row wins a tie, matching serial partial pivoting.
        int key = order * Group + lane;
        const scalar_t magnitude = isnan(row[k]) ? scalar_t(INFINITY) : abs(row[k]);
        scalar_t best = order >= k && lane < n ? magnitude : scalar_t(-1);
#pragma unroll
        for (int delta = Rows / 2; delta > 0; delta /= 2) {
            const scalar_t candidate = shuffle_down<Group>(best, delta, mask);
            const int candidate_key = shuffle_down<Group>(key, delta, mask);
            if (candidate > best || (candidate == best && candidate_key < key)) {
                best = candidate;
                key = candidate_key;
            }
        }
        key = shuffle<Group>(key, 0, mask);
        const int pivot_lane = key % Group;
        if (lane == k) pivot_lane_at_order = pivot_lane;
        if (order == k) order = key / Group;
        if (lane == pivot_lane) order = k;

        const scalar_t pivot = shuffle<Group>(row[k], pivot_lane, mask);
        if (pivot == 0 && first_singular == 0) first_singular = k + 1;
        const scalar_t pivot_rhs = shuffle<Group>(value, pivot_lane, mask);
        const bool eliminate = order > k && lane < n && pivot != 0;
        const scalar_t factor = eliminate ? row[k] / pivot : scalar_t(0);
        if (eliminate) value = fma(-factor, pivot_rhs, value);
#pragma unroll
        for (int col = k + 1; col < Rows; ++col) {
            const scalar_t pivot_value = shuffle<Group>(row[col], pivot_lane, mask);
            if (eliminate) row[col] = fma(-factor, pivot_value, row[col]);
        }
    }

#pragma unroll
    for (int k = Rows - 1; k >= 0; --k) {
        if (k >= n) continue;
        if (order == k) value /= row[k];
        const int pivot_lane = shuffle<Group>(pivot_lane_at_order, k, mask);
        const scalar_t solved = shuffle<Group>(value, pivot_lane, mask);
        if (order < k) value = fma(-row[k], solved, value);
    }
    if (lane < n && order < n) solution[order] = value;
    if (lane == 0) info[system] = first_singular;
}

template <typename scalar_t, int Rows, int Group = 32>
void launch_vector(const scalar_t* matrix, const scalar_t* rhs, scalar_t* solution, int* info,
                   int n, int batch, int64_t batch_stride, int64_t row_stride,
                   int64_t col_stride, cudaStream_t stream) {
    constexpr int systems = kThreads / Group;
    const int blocks = (batch + systems - 1) / systems;
    cutlass_lu_vector_kernel<scalar_t, Rows, Group><<<blocks, kThreads, 0, stream>>>(
        matrix, rhs, solution, info, n, batch, batch_stride, row_stride, col_stride);
}

// One block per larger single-RHS system. Eliminate a four-row tile across
// full subgroups and update the RHS during elimination. The back substitution
// also updates all remaining rows in parallel.
template <typename scalar_t>
__global__ void cutlass_lu_vector_large_kernel(
    const scalar_t* matrix, const scalar_t* rhs, scalar_t* solution, int* info,
    int n, int64_t matrix_batch_stride, int64_t matrix_row_stride,
    int64_t matrix_col_stride) {
    constexpr int Capacity = 64;
    __shared__ scalar_t lu[Capacity][Capacity + 1];
    __shared__ scalar_t work[Capacity];
    __shared__ scalar_t magnitudes[2];
    __shared__ int indices[2];
    const int thread = threadIdx.x;
    const int lane = thread % 32;
    const int subgroup = thread / 32;
    matrix += blockIdx.x * matrix_batch_stride;
    rhs += static_cast<int64_t>(blockIdx.x) * n;
    solution += static_cast<int64_t>(blockIdx.x) * n;

    for (int row = subgroup; row < n; row += 4) {
        for (int col = lane; col < n; col += 32) {
            lu[row][col] = matrix[row * matrix_row_stride + col * matrix_col_stride];
        }
    }
    if (thread < n) work[thread] = rhs[thread];
    __syncthreads();

    int first_singular = 0;
    for (int k = 0; k < n; ++k) {
        if (subgroup < 2) {
            scalar_t best = -1;
            if (thread >= k && thread < n) {
                const scalar_t value = lu[thread][k];
                best = isnan(value) ? scalar_t(INFINITY) : abs(value);
            }
            int index = thread;
#pragma unroll
            for (int delta = 16; delta > 0; delta /= 2) {
                const scalar_t candidate = shuffle_down(best, delta);
                const int candidate_index = shuffle_down(index, delta);
                if (candidate > best || (candidate == best && candidate_index < index)) {
                    best = candidate;
                    index = candidate_index;
                }
            }
            if (lane == 0) {
                magnitudes[subgroup] = best;
                indices[subgroup] = index;
            }
        }
        __syncthreads();

        const int pivot_row = magnitudes[1] > magnitudes[0] ? indices[1] : indices[0];
        if (thread == 0 && pivot_row != k) {
            const scalar_t old_rhs = work[k];
            work[k] = work[pivot_row];
            work[pivot_row] = old_rhs;
        }
        if (thread < n && pivot_row != k) {
            const scalar_t old = lu[k][thread];
            lu[k][thread] = lu[pivot_row][thread];
            lu[pivot_row][thread] = old;
        }
        __syncthreads();

        const scalar_t pivot = lu[k][k];
        if (pivot != 0) {
            if (thread > k && thread < n) {
                const scalar_t factor = lu[thread][k] / pivot;
                lu[thread][k] = factor;
                work[thread] = fma(-factor, work[k], work[thread]);
            }
            __syncthreads();

            for (int row = k + 1 + subgroup; row < n; row += 4) {
                const scalar_t factor = lu[row][k];
                for (int col = lane; col < n; col += 32) {
                    if (col > k) {
                        lu[row][col] = fma(-factor, lu[k][col], lu[row][col]);
                    }
                }
            }
        } else if (first_singular == 0) {
            first_singular = k + 1;
        }
        __syncthreads();
    }

    if (thread == 0) info[blockIdx.x] = first_singular;
    for (int k = n - 1; k >= 0; --k) {
        if (thread == k) {
            work[k] /= lu[k][k];
            solution[k] = work[k];
        }
        __syncthreads();
        if (thread < k) work[thread] = fma(-lu[thread][k], work[k], work[thread]);
        __syncthreads();
    }
}

template <typename scalar_t, int Capacity, bool Inverse, bool CheckLower = false, bool Registers = false>
__global__ void cutlass_lu_solve_kernel(
    const scalar_t* matrix, const scalar_t* rhs, scalar_t* solution,
    int* info, int n, int columns, int64_t matrix_batch_stride,
    int64_t matrix_row_stride, int64_t matrix_col_stride) {
    // Padding keeps shared loads of a pivot column free of FP32 bank conflicts.
    __shared__ scalar_t lu[Capacity][Capacity + 1];
    __shared__ int permutation[Capacity];
    __shared__ int pivot_row;
    __shared__ int first_singular;
    const int lane = threadIdx.x;
    matrix += blockIdx.x * matrix_batch_stride;
    solution += static_cast<int64_t>(blockIdx.x) * n * columns;
    if constexpr (!Inverse) {
        rhs += static_cast<int64_t>(blockIdx.x) * n * columns;
    }

    if constexpr (Registers) {
        // Publish the warp-local factors once. Logical row order gives the
        // same pivot ties as a serial partial-pivot search.
        if (lane < 32) {
            int order = lane;
            int first_singular = 0;
            scalar_t row[Capacity];
#pragma unroll
            for (int col = 0; col < Capacity; ++col) {
                row[col] = lane < n && col < n ? matrix[lane * matrix_row_stride + col * matrix_col_stride]
                                              : scalar_t(0);
            }
#pragma unroll
            for (int k = 0; k < Capacity; ++k) {
                if (k >= n) break;
                int key = order * 32 + lane;
                const scalar_t magnitude = abs(row[k]);
                scalar_t best = order >= k && lane < n ? magnitude : scalar_t(-1);
                if (isnan(best)) best = order == k ? scalar_t(INFINITY) : scalar_t(-1);
#pragma unroll
                for (int delta = Capacity / 2; delta > 0; delta /= 2) {
                    const scalar_t candidate = shuffle_down(best, delta);
                    const int candidate_key = shuffle_down(key, delta);
                    if (candidate > best || (candidate == best && candidate_key < key)) {
                        best = candidate;
                        key = candidate_key;
                    }
                }
                key = shuffle(key, 0);
                const int pivot_lane = key % 32;
                if (order == k) order = key / 32;
                if (lane == pivot_lane) order = k;
                const scalar_t pivot = shuffle(row[k], pivot_lane);
                if (pivot == 0 && first_singular == 0) first_singular = k + 1;
                const bool eliminate = order > k && lane < n && pivot != 0;
                if (eliminate) row[k] /= pivot;
#pragma unroll
                for (int col = k + 1; col < Capacity; ++col) {
                    const scalar_t pivot_value = shuffle(row[col], pivot_lane);
                    if (eliminate) row[col] = fma(-row[k], pivot_value, row[col]);
                }
            }
            if (lane < n) {
                permutation[order] = lane;
#pragma unroll
                for (int col = 0; col < Capacity; ++col) {
                    if (col < n) lu[order][col] = row[col];
                }
            }
            if (lane == 0) info[blockIdx.x] = first_singular;
        }
        __syncthreads();
    } else {
        bool general = false;
        for (int index = lane; index < n * n; index += blockDim.x) {
            const int row = index / n;
            const int col = index % n;
            const scalar_t entry = matrix[row * matrix_row_stride + col * matrix_col_stride];
            lu[row][col] = entry;
            if constexpr (CheckLower) {
                // With multipliers bounded by one, forward substitution on
                // the identity grows by at most 2^(Capacity - 1). Leave tiny
                // pivots to the general path to preserve overflow behavior.
                constexpr scalar_t min_diagonal =
                    std::numeric_limits<scalar_t>::min() * (uint64_t{1} << (Capacity - 1));
                general |= !isfinite(entry) || (col > row && entry != 0)
                    || (row == col && abs(entry) < min_diagonal);
                if (col < row) {
                    const scalar_t diagonal = matrix[col * matrix_row_stride + col];
                    general |= abs(entry) > abs(diagonal);
                }
            }
        }
        if (lane < n) permutation[lane] = lane;
        if (lane == 0) first_singular = 0;
        if constexpr (CheckLower) {
            if (!__syncthreads_or(general)) {
                // EXL3 supplies strided Cholesky blocks. The lower triangle
                // already gives the LU multipliers when no pivot can swap rows.
                __shared__ scalar_t values[Capacity][Capacity];
                for (int index = lane; index < n * n; index += blockDim.x) {
                    const int row = index / n;
                    const int col = index % n;
                    if (col < row) lu[row][col] /= lu[col][col];
                    values[row][col] = row == col ? scalar_t(1) : scalar_t(0);
                }
                __syncthreads();
                // Apply forward substitution to every column in pivot order.
                for (int k = 0; k < n - 1; ++k) {
                    const int remaining = n - k - 1;
                    for (int index = lane; index < remaining * (k + 1); index += blockDim.x) {
                        const int row = k + 1 + index / (k + 1);
                        const int col = index % (k + 1);
                        values[row][col] = fma(-lu[row][k], values[k][col], values[row][col]);
                    }
                    __syncthreads();
                }
                for (int index = lane; index < n * n; index += blockDim.x) {
                    const int col = index / n;
                    const int row = index % n;
                    solution[index] = row < col ? scalar_t(0) : values[row][col] / lu[row][row];
                }
                if (lane == 0) info[blockIdx.x] = 0;
                return;
            }
        } else {
            __syncthreads();
        }

#if defined(__HIP_PLATFORM_AMD__)
        const bool parallel_pivot = n >= 20;
#else
        constexpr bool parallel_pivot = false;
#endif
        for (int k = 0; k < n; ++k) {
            int best_row = k;
            scalar_t best = -1;
            if (parallel_pivot) {
                if (lane < 32) {
                    best_row = lane;
                    if (lane >= k && lane < n) {
                        const scalar_t magnitude = abs(lu[lane][k]);
                        // Preserve serial pivoting's initial NaN and ignore later NaNs.
                        best = isnan(magnitude) ? (lane == k ? scalar_t(INFINITY) : scalar_t(-1)) : magnitude;
                    }
#pragma unroll
                    for (int delta = 16; delta > 0; delta /= 2) {
                        const scalar_t candidate = shuffle_down(best, delta);
                        const int row = shuffle_down(best_row, delta);
                        if (candidate > best || (candidate == best && row < best_row)) {
                            best = candidate;
                            best_row = row;
                        }
                    }
                }
            } else if (lane == 0) {
                best = abs(lu[k][k]);
                for (int row = k + 1; row < n; ++row) {
                    const scalar_t magnitude = abs(lu[row][k]);
                    if (magnitude > best) {
                        best = magnitude;
                        best_row = row;
                    }
                }
            }
            if (lane == 0) {
                pivot_row = best_row;
                if (best == 0 && first_singular == 0) {
                    first_singular = k + 1;
                }
                const int original_row = permutation[k];
                permutation[k] = permutation[best_row];
                permutation[best_row] = original_row;
            }
            __syncthreads();

            if (lane < n && pivot_row != k) {
                const scalar_t value = lu[k][lane];
                lu[k][lane] = lu[pivot_row][lane];
                lu[pivot_row][lane] = value;
            }
            __syncthreads();

            const scalar_t pivot = lu[k][k];
            const int remaining = n - k - 1;
            if (lane < remaining && pivot != 0) {
                lu[k + 1 + lane][k] /= pivot;
            }
            __syncthreads();

            if (pivot != 0) {
                for (int index = lane; index < remaining * remaining; index += blockDim.x) {
                    const int row = k + 1 + index / remaining;
                    const int col = k + 1 + index % remaining;
                    lu[row][col] = fma(-lu[row][k], lu[k][col], lu[row][col]);
                }
            }
            __syncthreads();
        }

        if (lane == 0) info[blockIdx.x] = first_singular;
    }
    if (lane < columns) {
        // One thread solves each RHS column by substitution through L and U.
        // The register path keeps its per-thread local array; the shared-LU
        // path stages the running solution in the output column, which
        // already has one contiguous n-element slice per RHS, removing the
        // local-memory stack from large-batch launches.
        if constexpr (Registers) {
            scalar_t values[Capacity];
            for (int row = 0; row < n; ++row) {
                const int source = permutation[row];
                if constexpr (Inverse) {
                    values[row] = source == lane ? scalar_t(1) : scalar_t(0);
                } else {
                    values[row] = rhs[source * columns + lane];
                }
                for (int col = 0; col < row; ++col) {
                    values[row] = fma(-lu[row][col], values[col], values[row]);
                }
            }
            for (int row = n - 1; row >= 0; --row) {
                for (int col = row + 1; col < n; ++col) {
                    values[row] = fma(-lu[row][col], values[col], values[row]);
                }
                values[row] /= lu[row][row];
                solution[lane * n + row] = values[row];
            }
        } else {
            scalar_t* values = solution + lane * n;
            for (int row = 0; row < n; ++row) {
                const int source = permutation[row];
                scalar_t value;
                if constexpr (Inverse) {
                    value = source == lane ? scalar_t(1) : scalar_t(0);
                } else {
                    value = rhs[source * columns + lane];
                }
                for (int col = 0; col < row; ++col) {
                    value = fma(-lu[row][col], values[col], value);
                }
                values[row] = value;
            }
            for (int row = n - 1; row >= 0; --row) {
                scalar_t value = values[row];
                for (int col = row + 1; col < n; ++col) {
                    value = fma(-lu[row][col], values[col], value);
                }
                values[row] = value / lu[row][row];
            }
        }
    }
}

template <typename scalar_t, bool Inverse>
void launch_lu(const at::Tensor& matrix, const at::Tensor& rhs, at::Tensor& output,
               at::Tensor& info, int n, int columns, int batch, cudaStream_t stream) {
    const int64_t batch_stride = matrix.dim() == 3 ? matrix.stride(0) : n * n;
    const scalar_t* input = matrix.data_ptr<scalar_t>();
    const scalar_t* right = Inverse ? nullptr : rhs.data_ptr<scalar_t>();
    scalar_t* solution = output.data_ptr<scalar_t>();
    int* status = info.data_ptr<int>();
    const int64_t row_stride = matrix.stride(-2);
    const int64_t col_stride = matrix.stride(-1);
    if constexpr (!Inverse) {
        if (n > 32) {
            cutlass_lu_vector_large_kernel<scalar_t><<<batch, kThreads, 0, stream>>>(
                input, right, solution, status, n, batch_stride, row_stride, col_stride);
            return;
        }
        if (columns == 1 && n <= 32) {
            if (n <= 8) {
#if defined(__HIP_PLATFORM_AMD__)
                if (sizeof(scalar_t) == sizeof(float) || (n >= 6 && batch >= 256)) {
                    launch_vector<scalar_t, 8, 8>(
                        input, right, solution, status, n, batch, batch_stride, row_stride, col_stride, stream);
                    return;
                }
#endif
                launch_vector<scalar_t, 8>(
                    input, right, solution, status, n, batch, batch_stride, row_stride, col_stride, stream);
            } else if (n <= 16) {
#if defined(__HIP_PLATFORM_AMD__)
                constexpr int group = 16;
#else
                constexpr int group = 32;
#endif
                launch_vector<scalar_t, 16, group>(
                    input, right, solution, status, n, batch, batch_stride, row_stride, col_stride, stream);
            } else {
                launch_vector<scalar_t, 32>(
                    input, right, solution, status, n, batch, batch_stride, row_stride, col_stride, stream);
            }
            return;
        }
    }
    if constexpr (Inverse) {
        if (row_stride > n && col_stride == 1) {
            if (n <= 16) {
                cutlass_lu_solve_kernel<scalar_t, 16, true, true><<<batch, kThreads, 0, stream>>>(
                    input, right, solution, status, n, columns, batch_stride, row_stride, col_stride);
                return;
            }
#if defined(__HIP_PLATFORM_AMD__)
            cutlass_lu_solve_kernel<scalar_t, 32, true, true><<<batch, kThreads, 0, stream>>>(
                input, right, solution, status, n, columns, batch_stride, row_stride, col_stride);
            return;
#endif
        }
    }
#if defined(__HIP_PLATFORM_AMD__)
    const bool use_registers = n <= 8 || (n <= 16 && batch >= 128);
#else
    const bool fp32 = sizeof(scalar_t) == sizeof(float);
    const bool use_registers = fp32 ? (n <= 16 || n >= 25) : n >= 25;
#endif
    if (use_registers) {
        const int threads = columns <= 32 ? 32 : 64;
        if (n <= 8) {
            cutlass_lu_solve_kernel<scalar_t, 8, Inverse, false, true><<<batch, threads, 0, stream>>>(
                input, right, solution, status, n, columns, batch_stride, row_stride, col_stride);
        } else if (n <= 16) {
            cutlass_lu_solve_kernel<scalar_t, 16, Inverse, false, true><<<batch, threads, 0, stream>>>(
                input, right, solution, status, n, columns, batch_stride, row_stride, col_stride);
        } else {
            cutlass_lu_solve_kernel<scalar_t, 32, Inverse, false, true><<<batch, threads, 0, stream>>>(
                input, right, solution, status, n, columns, batch_stride, row_stride, col_stride);
        }
        return;
    }
    if (n <= 16) {
        cutlass_lu_solve_kernel<scalar_t, 16, Inverse><<<batch, kThreads, 0, stream>>>(
            input, right, solution, status, n, columns, batch_stride, row_stride, col_stride);
    } else {
        cutlass_lu_solve_kernel<scalar_t, 32, Inverse><<<batch, kThreads, 0, stream>>>(
            input, right, solution, status, n, columns, batch_stride, row_stride, col_stride);
    }
}

template <bool Inverse>
std::tuple<at::Tensor, at::Tensor> lu_solve(const at::Tensor& matrix, const at::Tensor& rhs) {
    TORCH_CHECK(matrix.is_cuda() && matrix.layout() == at::kStrided &&
                    (matrix.scalar_type() == at::kFloat || matrix.scalar_type() == at::kDouble),
                "native LU requires real FP32 or FP64 GPU matrices");
    TORCH_CHECK(matrix.dim() >= 2 && matrix.size(-1) == matrix.size(-2) &&
                    matrix.size(-1) >= 1 && matrix.size(-1) <= kMaxRows,
                "native LU requires square matrices with 1 to ", kMaxRows, " rows");
    TORCH_CHECK(matrix.dim() <= 3 || matrix.is_contiguous(),
                "native LU requires contiguous matrices with multiple batch dimensions");
    TORCH_CHECK(!matrix.is_neg(), "native LU requires resolved inputs");

    const int n = static_cast<int>(matrix.size(-1));
    const int64_t batch = matrix.numel() / (n * n);
    TORCH_CHECK(batch <= kMaxBatch, "native LU batch exceeds ", kMaxBatch);
    int columns = n;
    if constexpr (!Inverse) {
        TORCH_CHECK(rhs.device() == matrix.device() && rhs.scalar_type() == matrix.scalar_type() &&
                        rhs.layout() == at::kStrided && rhs.is_contiguous() && !rhs.is_neg(),
                    "native LU requires contiguous, matching GPU right-hand sides");
        TORCH_CHECK(rhs.dim() == matrix.dim() &&
                        rhs.sizes().slice(0, rhs.dim() - 1) ==
                            matrix.sizes().slice(0, matrix.dim() - 1),
                    "native LU requires matching matrix and right-hand-side dimensions");
        TORCH_CHECK(rhs.size(-1) <= kMaxRhs, "native LU right-hand side exceeds ", kMaxRhs);
        columns = static_cast<int>(rhs.size(-1));
    }
    TORCH_CHECK(n <= 32 || (!Inverse && columns == 1),
                "native LU above 32 rows requires a single RHS column");

    const c10::cuda::CUDAGuard guard(matrix.device());
    const auto batch_shape = matrix.sizes().slice(0, matrix.dim() - 2);
    auto output_shape = batch_shape.vec();
    output_shape.push_back(columns);
    output_shape.push_back(n);
    auto output = at::empty(output_shape, matrix.options()).transpose(-2, -1);
    auto info = at::empty(batch_shape, matrix.options().dtype(at::kInt));
    if (batch == 0 || columns == 0) {
        info.zero_();
        return {output, info};
    }
    const auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(matrix.scalar_type(), "gptqmodel_lu", [&] {
        launch_lu<scalar_t, Inverse>(matrix, rhs, output, info, n, columns, batch, stream);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output, info};
}

std::tuple<at::Tensor, at::Tensor> solve_ex(const at::Tensor& matrix, const at::Tensor& rhs) {
    return lu_solve<false>(matrix, rhs);
}

std::tuple<at::Tensor, at::Tensor> inv_ex(const at::Tensor& matrix) {
    return lu_solve<true>(matrix, at::Tensor());
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module, py::mod_gil_not_used()) {
    module.def("solve_ex", &solve_ex, py::arg("matrix"), py::arg("rhs"));
    module.def("inv_ex", &inv_ex, py::arg("matrix"));
}
