// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/_linalg_check_errors.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/extension.h>

#include <algorithm>
#include <limits>
#include <type_traits>
#include <tuple>

namespace {

constexpr int kMaxColumns = 128;
constexpr int kMaxRows = 256;
constexpr int kMaxSweeps = 30;
constexpr double kCorrelationTolerance = 1e-13;
constexpr int kHostStatusCapacity = 128;

template <int Lanes>
__device__ double sum_across_pair(double value) {
#pragma unroll
    for (int offset = Lanes / 2; offset; offset /= 2) {
#if defined(__HIP_PLATFORM_AMD__)
        value += __shfl_xor(value, offset, Lanes);
#else
        const unsigned group = ((1u << Lanes) - 1u) << ((threadIdx.x % 32) / Lanes * Lanes);
        value += __shfl_xor_sync(group, value, offset, Lanes);
#endif
    }
    return value;
}

__host__ __device__ int column_pitch(int length, int lanes) {
    return ((length + lanes - 1) / lanes) * lanes + (lanes / 2);
}

__device__ __forceinline__ double* v_column(
    double* v_shared, double* v_global, int col, int v_pitch, int shared_v_cols) {
    return col < shared_v_cols ? v_shared + col * v_pitch
                               : v_global + (col - shared_v_cols) * v_pitch;
}

struct JacobiShared {
    double norm[kMaxColumns];
    int order[kMaxColumns];
    int first_zero;
    int pivot;
    double projection[kMaxColumns];
    unsigned int system;
};

template <typename scalar_t, int Lanes, bool Inverse>
__device__ __forceinline__ void jacobi_svd_system(
    const scalar_t* input, scalar_t* u, scalar_t* singular, scalar_t* vh, int* info,
    double* work, double* v_shared, double* v_global, int shared_v_cols, double* leverage,
    JacobiShared& shared_state,
    int system, int rows, int cols, int work_pitch, int v_pitch, bool transposed, double atol, double rtol
) {
    // Each block stages B = A V and V in column-major order. FP64 preserves
    // small singular values without forming A^T A. Each round rotates disjoint
    // column pairs, so one block-wide barrier orders the rounds.
    auto& norm = shared_state.norm;
    auto& order = shared_state.order;
    int& first_zero = shared_state.first_zero;
    int& pivot = shared_state.pivot;
    auto& projection = shared_state.projection;

    const int tid = threadIdx.x;
    const int left_size = rows * cols;
    const scalar_t* matrix = input + static_cast<int64_t>(system) * left_size;
    bool nonfinite = false;
    for (int i = tid; i < left_size; i += blockDim.x) {
        const int col = i / rows;
        const int row = i % rows;
        const scalar_t x = transposed ? matrix[i] : matrix[row * cols + col];
        nonfinite |= !isfinite(x);
        work[col * work_pitch + row] = static_cast<double>(x);
    }
    for (int i = tid; i < cols * cols; i += blockDim.x) {
        const int col = i / cols;
        const int row = i % cols;
        v_column(v_shared, v_global, col, v_pitch, shared_v_cols)[row] =
            col == row ? 1.0 : 0.0;
    }
    if (__syncthreads_or(nonfinite)) {
        if (tid == 0) {
            info[system] = -4;  // LAPACK-compatible nonfinite-input status.
        }
        return;
    }

    const int even_cols = cols + cols % 2;
    const int rounds = even_cols - 1;
    const int pair = tid / Lanes;
    const int lane = tid % Lanes;
    const bool active = pair < even_cols / 2;
    bool converged = false;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        bool changed = false;
        int p = pair;
        int q = rounds - pair;
        for (int round = 0; round < rounds; ++round) {
            if (active) {
                if (q < cols) {
                    double* bp = work + p * work_pitch;
                    double* bq = work + q * work_pitch;
                    double alpha = 0.0;
                    double beta = 0.0;
                    double gamma = 0.0;
                    for (int row = lane; row < rows; row += Lanes) {
                        const double x = bp[row];
                        const double y = bq[row];
                        alpha = fma(x, x, alpha);
                        beta = fma(y, y, beta);
                        gamma = fma(x, y, gamma);
                    }
                    alpha = sum_across_pair<Lanes>(alpha);
                    beta = sum_across_pair<Lanes>(beta);
                    gamma = sum_across_pair<Lanes>(gamma);
                    constexpr double correlation =
                        std::is_same_v<scalar_t, float> ? kCorrelationTolerance : 1e-14;
                    if (gamma * gamma > (correlation * correlation) * alpha * beta) {
                        const double diff = 0.5 * (beta - alpha);
                        // Scale by an exact power of two before using the
                        // hardware FP32 reciprocal and square root. Retain
                        // gamma in FP64 so even a tiny rotation stays nonzero.
                        const double magnitude = fmax(fabs(diff), fabs(gamma));
                        const auto exponent = __double_as_longlong(magnitude) & 0x7ff0000000000000LL;
                        const double scale = __longlong_as_double(0x7fe0000000000000LL - exponent);
                        double cosine;
                        double sine;
                        if constexpr (std::is_same_v<scalar_t, float>) {
                            const float delta = diff * scale;
                            const float gram = gamma * scale;
                            const float denominator = delta + copysignf(sqrtf(delta * delta + gram * gram), delta);
                            const double t = (gamma * scale) * (1.0f / denominator);
                            // Refine the cosine in FP64 so repeated rotations
                            // preserve the norms of the accumulated vectors.
                            const double normalizer = 1.0 + t * t;
                            const double seed = rsqrtf(static_cast<float>(normalizer));
                            cosine = seed * fma(-0.5 * normalizer, seed * seed, 1.5);
                            sine = cosine * t;
                        } else {
                            const double delta = diff * scale;
                            const double gram = gamma * scale;
                            const double denominator = delta + copysign(sqrt(delta * delta + gram * gram), delta);
                            const double t = (gamma * scale) / denominator;
                            const double normalizer = 1.0 + t * t;
                            const double seed = rsqrt(normalizer);
                            cosine = seed * fma(-0.5 * normalizer, seed * seed, 1.5);
                            sine = cosine * t;
                        }
                        for (int row = lane; row < rows; row += Lanes) {
                            const double x = bp[row];
                            const double y = bq[row];
                            bp[row] = fma(-sine, y, cosine * x);
                            bq[row] = fma(sine, x, cosine * y);
                        }
                        double* vp = v_column(v_shared, v_global, p, v_pitch, shared_v_cols);
                        double* vq = v_column(v_shared, v_global, q, v_pitch, shared_v_cols);
                        for (int row = lane; row < cols; row += Lanes) {
                            const double x = vp[row];
                            const double y = vq[row];
                            vp[row] = fma(-sine, y, cosine * x);
                            vq[row] = fma(sine, x, cosine * y);
                        }
                        changed = true;
                    }
                }
                p = p + 1 == rounds ? 0 : p + 1;
                if (pair != 0) {
                    q = q + 1 == rounds ? 0 : q + 1;
                }
            }
            __syncthreads();
        }
        if (!__syncthreads_or(changed)) {
            converged = true;
            break;
        }
    }
    if (tid == 0) {
        info[system] = converged ? 0 : 1;
    }
    if (!converged) {
        return;
    }

    for (int col = pair; col < cols; col += blockDim.x / Lanes) {
        double square = 0.0;
        for (int row = lane; row < rows; row += Lanes) {
            const double value = work[col * work_pitch + row];
            square = fma(value, value, square);
        }
        square = sum_across_pair<Lanes>(square);
        if (lane == 0) {
            norm[col] = sqrt(square);
        }
    }
    __syncthreads();

    if constexpr (Inverse) {
        // B = U S, so A+ = V diag(1 / S^2) B^T. Fold the cutoff and
        // reciprocal into the work columns before forming that product.
        if (tid == 0) {
            double largest = 0.0;
            for (int col = 0; col < cols; ++col) {
                largest = fmax(largest, norm[col]);
            }
            const float largest_f32 = static_cast<float>(largest);
            const double cutoff = fmax(atol, rtol * largest_f32);
            const double margin = (2.0 * std::numeric_limits<float>::epsilon()) * largest_f32;
            if (!isfinite(largest_f32)) {
                info[system] = 1;
            }
            for (int col = 0; col < cols; ++col) {
                const float value = static_cast<float>(norm[col]);
                // Round-off in the two solvers can flip the rank decision
                // here. Let the checked caller retry with torch.
                if ((value > 0.0f && fabs(value - cutoff) <= margin)
                    || (value > cutoff && norm[col] < 1.0 / std::numeric_limits<float>::max())) {
                    info[system] = 1;
                }
                norm[col] = value > cutoff ? 1.0 / (norm[col] * norm[col]) : 0.0;
            }
        }
        __syncthreads();
        for (int col = pair; col < cols; col += blockDim.x / Lanes) {
            const double weight = norm[col];
            for (int row = lane; row < rows; row += Lanes) {
                work[col * work_pitch + row] *= weight;
            }
        }
        __syncthreads();
        scalar_t* inverse = u + static_cast<int64_t>(system) * left_size;
        for (int i = tid; i < left_size; i += blockDim.x) {
            const int row = transposed ? i / cols : i % rows;
            const int col = transposed ? i % cols : i / rows;
            double value = 0.0;
            for (int j = 0; j < cols; ++j) {
                value = fma(v_column(v_shared, v_global, j, v_pitch, shared_v_cols)[col],
                            work[j * work_pitch + row], value);
            }
            inverse[i] = static_cast<scalar_t>(value);
        }
        return;
    }

    if (tid == 0) {
        // Stable descending insertion order for equal singular values.
        for (int col = 0; col < cols; ++col) {
            int j = col;
            while (j > 0 && norm[order[j - 1]] < norm[col]) {
                order[j] = order[j - 1];
                --j;
            }
            order[j] = col;
        }
        first_zero = cols;
        while (first_zero > 0 && norm[order[first_zero - 1]] == 0.0) {
            --first_zero;
        }
    }
    __syncthreads();
    scalar_t* s = singular + static_cast<int64_t>(system) * cols;
    for (int col = pair; col < cols; col += blockDim.x / Lanes) {
        const int source = order[col];
        if (lane == 0) {
            s[col] = static_cast<scalar_t>(norm[source]);
        }
        if (norm[source] > 0.0) {
            const double scale = 1.0 / norm[source];
            for (int row = lane; row < rows; row += Lanes) {
                work[source * work_pitch + row] *= scale;
            }
        }
    }
    __syncthreads();
    // An exact zero singular value leaves B / S undefined. Complete the
    // left basis with twice-orthogonalized unit coordinate vectors.
    if (first_zero == 0) {
        for (int i = tid; i < left_size; i += blockDim.x) {
            const int row = i % rows;
            const int col = i / rows;
            work[order[col] * work_pitch + row] = row == col ? 1.0 : 0.0;
        }
    } else if (first_zero < cols) {
        for (int row = tid; row < rows; row += blockDim.x) {
            double sum = 0.0;
            for (int j = 0; j < first_zero; ++j) {
                const double x = work[order[j] * work_pitch + row];
                sum = fma(x, x, sum);
            }
            leverage[row] = sum;
        }
        __syncthreads();
        for (int col = first_zero; col < cols; ++col) {
            if (tid == 0) {
                // The smallest row leverage gives a vector outside the span.
                pivot = 0;
                for (int row = 1; row < rows; ++row) {
                    if (leverage[row] < leverage[pivot]) {
                        pivot = row;
                    }
                }
            }
            __syncthreads();
            double* basis = work + order[col] * work_pitch;
            for (int row = tid; row < rows; row += blockDim.x) {
                basis[row] = row == pivot ? 1.0 : 0.0;
            }
            __syncthreads();
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = pair; j < col; j += blockDim.x / Lanes) {
                    const double* previous = work + order[j] * work_pitch;
                    double dot = 0.0;
                    for (int row = lane; row < rows; row += Lanes) {
                        dot = fma(basis[row], previous[row], dot);
                    }
                    dot = sum_across_pair<Lanes>(dot);
                    if (lane == 0) {
                        projection[j] = dot;
                    }
                }
                __syncthreads();
                for (int row = tid; row < rows; row += blockDim.x) {
                    double value = basis[row];
                    for (int j = 0; j < col; ++j) {
                        value = fma(-projection[j], work[order[j] * work_pitch + row], value);
                    }
                    basis[row] = value;
                }
                __syncthreads();
            }
            if (pair == 0) {
                double square = 0.0;
                for (int row = lane; row < rows; row += Lanes) {
                    square = fma(basis[row], basis[row], square);
                }
                const double scale = rsqrt(sum_across_pair<Lanes>(square));
                for (int row = lane; row < rows; row += Lanes) {
                    const double value = basis[row] * scale;
                    basis[row] = value;
                    leverage[row] = fma(value, value, leverage[row]);
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();

    scalar_t* left = u + static_cast<int64_t>(system) * (transposed ? cols * cols : left_size);
    scalar_t* right = vh + static_cast<int64_t>(system) * (transposed ? left_size : cols * cols);
    for (int i = tid; i < left_size; i += blockDim.x) {
        const int col = i % cols;
        const int row = i / cols;
        const scalar_t value = static_cast<scalar_t>(work[order[col] * work_pitch + row]);
        if (transposed) {
            right[col * rows + row] = value;
        } else {
            left[i] = value;
        }
    }
    for (int i = tid; i < cols * cols; i += blockDim.x) {
        const int col = i % cols;
        const int row = i / cols;
        const scalar_t value = static_cast<scalar_t>(
            v_column(v_shared, v_global, order[col], v_pitch, shared_v_cols)[row]);
        if (transposed) {
            left[i] = value;
        } else {
            right[col * cols + row] = value;
        }
    }
}

template <typename scalar_t, int Lanes, bool Inverse>
__global__ void cutlass_jacobi_svd_kernel(
    const scalar_t* input, scalar_t* u, scalar_t* singular, scalar_t* vh, int* info,
    double* global_work, double* global_v, bool shared_work, int shared_v_cols,
    bool leverage_shared, int rows, int cols, bool transposed, double atol, double rtol,
    unsigned int count, unsigned int* counter
) {
    extern __shared__ double shared[];
    const int work_pitch = column_pitch(rows, Lanes);
    const int v_pitch = column_pitch(cols, Lanes);
    const int work_size = cols * work_pitch;
    const int global_v_cols = cols - shared_v_cols;
    const int global_v_stride = global_v_cols * v_pitch + rows;
    // Work and a prefix of the right-vector columns can live in dynamic shared
    // memory; the remainder stays in the bounded global workspace.
    double* work = shared_work ? shared : global_work + static_cast<int64_t>(blockIdx.x) * work_size;
    double* v_shared = shared + (shared_work ? work_size : 0);
    double* v_global = global_v ? global_v + static_cast<int64_t>(blockIdx.x) * global_v_stride : nullptr;
    double* leverage = leverage_shared ? v_shared + cols * v_pitch
                                       : v_global + global_v_cols * v_pitch;
    __shared__ JacobiShared state;
    // With a bounded global workspace, resident blocks pull matrices from the
    // atomic queue and reuse their slot instead of allocating one per matrix.
    if (threadIdx.x == 0) {
        state.system = counter != nullptr ? atomicAdd(counter, 1u) : blockIdx.x;
    }
    __syncthreads();
    while (state.system < count) {
        const int system = static_cast<int>(state.system);
        jacobi_svd_system<scalar_t, Lanes, Inverse>(
            input, u, singular, vh, info, work, v_shared, v_global, shared_v_cols, leverage, state,
            system, rows, cols, work_pitch, v_pitch, transposed, atol, rtol);
        if (counter == nullptr) {
            break;
        }
        if (threadIdx.x == 0) {
            state.system = atomicAdd(counter, 1u);
        }
        __syncthreads();
    }
}

void check_matrix(const at::Tensor& matrix) {
    TORCH_CHECK(matrix.is_cuda() &&
                    (matrix.scalar_type() == at::kFloat || matrix.scalar_type() == at::kDouble) &&
                    matrix.is_contiguous() && !matrix.is_neg() && matrix.dim() >= 2,
                "Expected contiguous CUDA/HIP FP32 or FP64 matrices");
    const int64_t m = matrix.size(-2);
    const int64_t n = matrix.size(-1);
    TORCH_CHECK(m > 0 && n > 0 && std::min(m, n) <= kMaxColumns && std::max(m, n) <= kMaxRows,
                "Jacobi SVD matrix dimensions out of range");
    TORCH_CHECK(matrix.numel() / (m * n) <= std::numeric_limits<int32_t>::max(),
                "Too many matrices for the Jacobi SVD grid");
}

template <typename scalar_t, bool Inverse>
void run_jacobi(
    const at::Tensor& matrix, at::Tensor& out, const at::Tensor& s, const at::Tensor& vh, double atol, double rtol
) {
    const int m = matrix.size(-2);
    const int n = matrix.size(-1);
    const int rows = std::max(m, n);
    const int cols = std::min(m, n);
    const int64_t count = matrix.numel() / (m * n);
    if (count == 0) {
        return;
    }

    const int lanes = rows > 48 && cols <= 64 ? 16 : 8;
    const int threads = ((lanes * ((cols + 1) / 2) + 63) / 64) * 64;
    const int v_pitch = column_pitch(cols, lanes);
    const int work_size = cols * column_pitch(rows, lanes);
    const size_t work_bytes = sizeof(double) * work_size;
    const size_t v_column_bytes = sizeof(double) * v_pitch;
    const size_t static_bytes = sizeof(double) * (2 * kMaxColumns)
        + sizeof(int) * (kMaxColumns + 3);
    // Allow for alignment of the statically allocated shared arrays.
    const size_t static_reserve = (static_bytes + 255) / 256 * 256;
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    const size_t shared_limit = properties->sharedMemPerBlock;
    const size_t default_capacity = shared_limit > static_reserve ? shared_limit - static_reserve : 0;
    size_t max_capacity = default_capacity;
#if !defined(__HIP_PLATFORM_AMD__)
    const size_t optin_capacity = properties->sharedMemPerBlockOptin > static_reserve
        ? properties->sharedMemPerBlockOptin - static_reserve : 0;
    if (optin_capacity > max_capacity) {
        max_capacity = optin_capacity;
    }
#endif
#if defined(__HIP_PLATFORM_AMD__)
    // Keep the validated HIP placement: shared only when both buffers fit
    // together or the right vectors alone fit; otherwise both stay global.
    const size_t v_bytes = sizeof(double) * cols * v_pitch + sizeof(double) * rows;
    const size_t bytes = work_bytes + v_bytes;
    bool shared_work = bytes <= default_capacity;
    const bool v_only = !shared_work && v_bytes <= default_capacity;
    const int shared_v_cols = (shared_work || v_only) ? cols : 0;
    const bool leverage_shared = shared_work || v_only;
    const size_t shared_bytes = (shared_work ? work_bytes : 0)
        + (shared_work || v_only ? v_bytes - sizeof(double) * rows : 0)
        + (leverage_shared ? sizeof(double) * rows : 0);
#else
    // Fill shared memory with the work buffer first, then as many whole
    // right-vector columns as fit. The rest of the right vectors and the
    // leverage vector stay in the bounded global workspace.
    const bool shared_work = work_bytes <= max_capacity;
    const size_t remaining = max_capacity - (shared_work ? work_bytes : 0);
    int shared_v_cols = static_cast<int>(remaining / v_column_bytes);
    if (shared_v_cols > cols) {
        shared_v_cols = cols;
    }
    size_t shared_bytes = (shared_work ? work_bytes : 0)
        + static_cast<size_t>(shared_v_cols) * v_column_bytes;
    const bool leverage_shared = shared_v_cols == cols
        && shared_bytes + sizeof(double) * rows <= max_capacity;
    if (leverage_shared) {
        shared_bytes += sizeof(double) * rows;
    }
#endif
#if !defined(__HIP_PLATFORM_AMD__)
    if (shared_bytes > default_capacity) {
        const size_t optin_bytes = properties->sharedMemPerBlockOptin - static_reserve;
        if (lanes == 16) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                cutlass_jacobi_svd_kernel<scalar_t, 16, Inverse>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, optin_bytes));
        } else {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                cutlass_jacobi_svd_kernel<scalar_t, 8, Inverse>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, optin_bytes));
        }
    }
#endif
    const int global_v_cols = cols - shared_v_cols;
    const bool has_global_v = global_v_cols > 0 || !leverage_shared;
    const int global_per_block = (shared_work ? 0 : work_size)
        + (has_global_v ? global_v_cols * v_pitch + rows : 0);
    const bool has_global = global_per_block > 0;
    const auto stream = at::cuda::getCurrentCUDAStream();
    int grid_blocks = static_cast<int>(count);
    at::Tensor counter;
    unsigned int* counter_ptr = nullptr;
    if (has_global && count > 0) {
        // Cap the global workspace at one resident wave. Larger batches reuse
        // those slots through the kernel's atomic work queue.
        int active_blocks = 0;
        if (lanes == 16) {
            C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks, cutlass_jacobi_svd_kernel<scalar_t, 16, Inverse>, threads, shared_bytes));
        } else {
            C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks, cutlass_jacobi_svd_kernel<scalar_t, 8, Inverse>, threads, shared_bytes));
        }
        const int64_t resident_blocks = std::max<int64_t>(
            1, static_cast<int64_t>(active_blocks) * properties->multiProcessorCount);
        if (count > resident_blocks) {
            grid_blocks = static_cast<int>(resident_blocks);
            counter = at::empty({1}, matrix.options().dtype(at::kInt));
            C10_CUDA_CHECK(cudaMemsetAsync(counter.data_ptr<int>(), 0, sizeof(int), stream));
            counter_ptr = reinterpret_cast<unsigned int*>(counter.data_ptr<int>());
        }
    }
    at::Tensor global_work;
    if (has_global) {
        global_work = at::empty({grid_blocks, global_per_block}, matrix.options().dtype(at::kDouble));
    }
    auto* base = has_global ? global_work.data_ptr<double>() : nullptr;
    auto* work_data = shared_work ? nullptr : base;
    auto* v_data = has_global_v
        ? base + (shared_work ? 0 : static_cast<int64_t>(grid_blocks) * work_size)
        : nullptr;

    auto info = at::empty({count}, matrix.options().dtype(at::kInt));
    const auto* input = matrix.const_data_ptr<scalar_t>();
    auto* u_data = out.data_ptr<scalar_t>();
    auto* s_data = Inverse ? nullptr : s.data_ptr<scalar_t>();
    auto* vh_data = Inverse ? nullptr : vh.data_ptr<scalar_t>();
    auto* status = info.data_ptr<int>();
    const unsigned int systems = static_cast<unsigned int>(count);
    if (lanes == 16) {
        cutlass_jacobi_svd_kernel<scalar_t, 16, Inverse><<<grid_blocks, threads, shared_bytes, stream>>>(
            input, u_data, s_data, vh_data, status, work_data, v_data, shared_work, shared_v_cols,
            leverage_shared, rows, cols, m < n, atol, rtol, systems, counter_ptr
        );
    } else {
        cutlass_jacobi_svd_kernel<scalar_t, 8, Inverse><<<grid_blocks, threads, shared_bytes, stream>>>(
            input, u_data, s_data, vh_data, status, work_data, v_data, shared_work, shared_v_cols,
            leverage_shared, rows, cols, m < n, atol, rtol, systems, counter_ptr
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (count <= kHostStatusCapacity) {
        // The checked API already waits for convergence status. Copy the
        // bounded flags directly to avoid a separate device reduction.
        int host_status[kHostStatusCapacity];
        c10::cuda::memcpy_and_sync(host_status, status, count * sizeof(int), cudaMemcpyDeviceToHost, stream);
        if (std::none_of(host_status, host_status + count, [](int value) { return value != 0; })) {
            return;
        }
    }
    at::_linalg_check_errors(info, "linalg.svd", matrix.dim() == 2);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> svd(const at::Tensor& matrix) {
    check_matrix(matrix);
    const c10::cuda::CUDAGuard guard(matrix.device());
    auto u_shape = matrix.sizes().vec();
    auto vh_shape = u_shape;
    const int64_t cols = std::min(matrix.size(-2), matrix.size(-1));
    u_shape.back() = cols;
    vh_shape[vh_shape.size() - 2] = cols;
    auto s_shape = u_shape;
    s_shape.erase(s_shape.end() - 2);
    auto u = at::empty(u_shape, matrix.options());
    auto s = at::empty(s_shape, matrix.options());
    auto vh = at::empty(vh_shape, matrix.options());
    AT_DISPATCH_FLOATING_TYPES(matrix.scalar_type(), "jacobi_svd", [&] {
        run_jacobi<scalar_t, false>(matrix, u, s, vh, 0.0, 0.0);
    });
    return {u, s, vh};
}

at::Tensor pinv(const at::Tensor& matrix, double atol, double rtol) {
    check_matrix(matrix);
    const c10::cuda::CUDAGuard guard(matrix.device());
    auto shape = matrix.sizes().vec();
    std::iter_swap(shape.end() - 2, shape.end() - 1);
    auto result = at::empty(shape, matrix.options());
    AT_DISPATCH_FLOATING_TYPES(matrix.scalar_type(), "jacobi_pinv", [&] {
        run_jacobi<scalar_t, true>(matrix, result, {}, {}, atol, rtol);
    });
    return result;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m, pybind11::mod_gil_not_used()) {
    m.def("svd", &svd, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("pinv", &pinv, pybind11::call_guard<pybind11::gil_scoped_release>());
}
