// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace {

constexpr int kTile = 32;
constexpr int kThreads = 256;

__device__ float root(float value) { return sqrtf(value); }
__device__ double root(double value) { return sqrt(value); }

__device__ float subtract_product(float value, float left, float right) {
    return fmaf(-left, right, value);
}

__device__ double subtract_product(double value, double left, double right) {
    return fma(-left, right, value);
}

// The same right-looking factorization serves the batched small-matrix case
// and the diagonal tile of a large matrix. A block owns its complete tile.
template <typename scalar_t, int Tile, bool DeferScale = false>
__device__ void factor_staged(
    scalar_t (*tile)[Tile + 1],
    scalar_t* factor,
    int32_t* info,
    int n,
    int width,
    int offset,
    int batch) {
    __shared__ int32_t failures[2];
    __shared__ scalar_t reciprocal[DeferScale ? Tile : 1];
    __shared__ uint16_t pairs[Tile * (Tile + 1) / 2];
    const int tid = threadIdx.x;
    const int base = batch * n * n;
    const int total = width * (width + 1) / 2;
    for (int col = tid; col < width; col += blockDim.x) {
        const int start = col * width - col * (col - 1) / 2;
        for (int row = col; row < width; ++row) {
            pairs[start + row - col] = static_cast<uint16_t>((row << 8) | col);
        }
    }
    __syncthreads();
    if (tid == 0) {
        const scalar_t pivot = tile[0][0];
        failures[0] = pivot > 0 ? 0 : offset + 1;
        if (failures[0] == 0) {
            tile[0][0] = root(pivot);
            reciprocal[0] = scalar_t(1) / tile[0][0];
        }
    }
    __syncthreads();

    // Write the next pivot status separately from the value other warps
    // may still be reading at the beginning of this round.
    int failed_pivot = failures[0];
    for (int pivot = 0; pivot + 1 < width && failed_pivot == 0; ++pivot) {
        const int next = pivot + 1;
        const scalar_t inverse_pivot = reciprocal[DeferScale ? pivot : 0];
        if constexpr (!DeferScale) {
            if (tid < width - next) {
                tile[next + tid][pivot] *= inverse_pivot;
            }
            __syncthreads();
        }
        const int begin = next * width - next * (next - 1) / 2;
        for (int item = begin + tid; item < total; item += blockDim.x) {
            const int packed = pairs[item];
            const int row = packed >> 8;
            const int col = packed & 0xff;
            scalar_t left = tile[row][pivot];
            scalar_t right = tile[col][pivot];
            // For small FP32 factors, scale both operands in registers
            // instead of synchronizing a shared-memory column write.
            if constexpr (DeferScale) {
                left *= inverse_pivot;
                right *= inverse_pivot;
            }
            scalar_t updated = subtract_product(tile[row][col], left, right);
            if (row == next && col == next) {
                const bool success = updated > 0;
                failures[next % 2] = success ? 0 : offset + next + 1;
                if (success) {
                    updated = root(updated);
                    reciprocal[DeferScale ? next : 0] = scalar_t(1) / updated;
                }
            }
            tile[row][col] = updated;
        }
        __syncthreads();
        failed_pivot = failures[next % 2];
    }

    if (tid == 0) {
        info[batch] = failed_pivot;
    }
    const int factored = failed_pivot == 0 ? width : failed_pivot - offset - 1;
    for (int item = tid; item < Tile * Tile; item += blockDim.x) {
        const int row = item / Tile;
        const int col = item % Tile;
        if (row < width && col < width) {
            scalar_t value = row >= col ? tile[row][col] : scalar_t(0);
            if constexpr (DeferScale) {
                if (row > col && col < factored) {
                    value *= reciprocal[col];
                }
            }
            factor[base + (offset + row) * n + offset + col] = value;
        }
    }
}

template <typename scalar_t, int Tile, bool DeferScale = false>
__device__ void factor_tile(const scalar_t* input, scalar_t* factor, int32_t* info,
                            int n, int row_stride, int col_stride, int offset, int batch) {
    __shared__ scalar_t tile[Tile][Tile + 1];
    const int width = min(Tile, n - offset);
    const int base = batch * n * n;
    for (int item = threadIdx.x; item < Tile * Tile; item += blockDim.x) {
        const int row = item / Tile;
        const int col = item % Tile;
        if (row < width && row >= col) {
            tile[row][col] = input[base + (offset + row) * row_stride + (offset + col) * col_stride];
        }
    }
    factor_staged<scalar_t, Tile, DeferScale>(tile, factor, info, n, width, offset, batch);
}

template <typename scalar_t, int Tile>
__global__ void cutlass_factor_diagonal(
    const scalar_t* input, scalar_t* factor, int32_t* info, int n, int row_stride, int col_stride) {
    if constexpr (std::is_same_v<scalar_t, float>) {
        if (n >= 12) {
            factor_tile<scalar_t, Tile, true>(input, factor, info, n, row_stride, col_stride, 0, blockIdx.x);
            return;
        }
    }
    factor_tile<scalar_t, Tile>(input, factor, info, n, row_stride, col_stride, 0, blockIdx.x);
}

// One subgroup owns each small matrix. Each lane keeps a complete row
// in registers and broadcasts its normalized entry for the trailing update.
template <int Width, typename T>
__device__ T subgroup_read(T value, int source) {
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl(value, source, Width);
#else
    constexpr unsigned int lanes = 0xffffffffu >> (32 - Width);
    const int start = (threadIdx.x % 32) / Width * Width;
    return __shfl_sync(lanes << start, value, source, Width);
#endif
}

template <typename T, int Width>
__device__ void factor_register_tile(
    const T* input, T* factor, int32_t* info, int n, int row_stride, int col_stride,
    int output_stride, int offset) {
    const int row = threadIdx.x % Width;
    T values[Width];
    #pragma unroll
    for (int col = 0; col < Width; ++col) {
        values[col] = row < n && col <= row ? input[row * row_stride + col * col_stride] : T(0);
    }

    int failure = 0;
    #pragma unroll
    for (int pivot = 0; pivot < Width; ++pivot) {
        if (pivot >= n) break;
        const T diagonal = subgroup_read<Width>(values[pivot], pivot);
        if (!(diagonal > 0)) {
            failure = pivot + 1;
            break;
        }
        T reciprocal = 0;
        if (row == pivot) {
            values[pivot] = root(diagonal);
            reciprocal = T(1) / values[pivot];
        }
        reciprocal = subgroup_read<Width>(reciprocal, pivot);
        if (row > pivot) values[pivot] *= reciprocal;
        #pragma unroll
        for (int col = pivot + 1; col < Width; ++col) {
            const T right = subgroup_read<Width>(values[pivot], col);
            if (col <= row) {
                values[col] = subtract_product(values[col], values[pivot], right);
            }
        }
    }

    if (row < n) {
        #pragma unroll
        for (int col = 0; col < Width; ++col) {
            if (col < n) factor[row * output_stride + col] = values[col];
        }
    }
    if (row == 0) *info = failure == 0 ? 0 : offset + failure;
}

template <typename T, int Width>
__global__ void cutlass_factor_subgroup(
    const T* input, T* factor, int32_t* info, int n, int batch, int row_stride, int col_stride) {
    const int system = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
    if (system >= batch) return;
    const int base = system * n * n;
    factor_register_tile<T, Width>(input + base, factor + base, info + system, n, row_stride, col_stride, n, 0);
}

// Each block owns a copy tile. The leading block reads its input directly
// and writes the finished factor, with no overlap with the other copy blocks.
template <typename T, bool Register>
__global__ void cutlass_copy_and_factor(const T* input, T* output, int32_t* status, int n,
                                int row_stride, int col_stride) {
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        if constexpr (Register) {
            if (threadIdx.x < kTile) {
                factor_register_tile<T, kTile>(input, output, status, kTile, row_stride, col_stride, n, 0);
            }
        } else {
            factor_tile<T, kTile>(input, output, status, n, row_stride, col_stride, 0, 0);
        }
        return;
    }
    for (int item = threadIdx.x; item < kTile * kTile; item += blockDim.x) {
        const int row = blockIdx.y * kTile + item / kTile;
        const int col = blockIdx.x * kTile + item % kTile;
        if (row < n && col < n) {
            output[row * n + col] = row >= col ? input[row * row_stride + col * col_stride] : T(0);
        }
    }
}

// Forward substitution on transposed panel rows. Each thread solves one row.
// Shared memory stores the solved panel transposed for coalesced access
// across rows in the next substitution step.
template <typename scalar_t>
__global__ void cutlass_solve_panel(scalar_t* matrix, const int32_t* info, int n, int offset) {
    if (*info != 0) {
        return;
    }
    __shared__ scalar_t diagonal[kTile][kTile + 1];
    __shared__ scalar_t panel[kTile][kTile + 1];
    __shared__ scalar_t reciprocal[kTile];
    const int lane = threadIdx.x;
    const int first_row = offset + (blockIdx.x + 1) * kTile;
    const int rhs_row = first_row + lane;
    reciprocal[lane] = scalar_t(1) / matrix[(offset + lane) * n + offset + lane];
    for (int row = 0; row < kTile; ++row) {
        diagonal[row][lane] = matrix[(offset + row) * n + offset + lane];
        panel[row][lane] = first_row + row < n
                               ? matrix[(first_row + row) * n + offset + lane]
                               : 0;
    }
    __syncthreads();

    // Load the row before any thread reuses the shared panel as transposed storage.
    scalar_t rhs[kTile];
    #pragma unroll
    for (int col = 0; col < kTile; ++col) {
        rhs[col] = panel[lane][col];
    }
    __syncthreads();
    if (rhs_row < n) {
        #pragma unroll
        for (int pivot = 0; pivot < kTile; ++pivot) {
            rhs[pivot] *= reciprocal[pivot];
            #pragma unroll
            for (int col = pivot + 1; col < kTile; ++col) {
                rhs[col] = subtract_product(rhs[col], rhs[pivot], diagonal[col][pivot]);
            }
            panel[pivot][lane] = rhs[pivot];
        }
    }
    __syncthreads();
    for (int row = 0; row < kTile; ++row) {
        if (first_row + row < n) {
            matrix[(first_row + row) * n + offset + lane] = panel[lane][row];
        }
    }
}

// Each block updates one tile of the lower trailing triangle. Each thread
// accumulates a 4x4 output patch in FP32 or FP64, matching the input dtype.
template <typename scalar_t, bool Register>
__global__ void cutlass_update_trailing(
    scalar_t* matrix, const int32_t* info, int32_t* next_info, int n, int offset) {
    const int tile = blockIdx.x;
    if (*info != 0) {
        if (tile == 0 && threadIdx.x == 0) {
            *next_info = *info;
        }
        return;
    }
    const int tile_row = static_cast<int>((sqrtf(8.0f * tile + 1.0f) - 1.0f) * 0.5f);
    const int tile_col = tile - tile_row * (tile_row + 1) / 2;
    const int first_row = offset + (tile_row + 1) * kTile;
    const int first_col = offset + (tile_col + 1) * kTile;
    constexpr int kLanes = 8;
    constexpr int kPatch = kTile / kLanes;
    __shared__ scalar_t lhs[kTile][kTile + 1];
    __shared__ scalar_t rhs[kTile][kTile + 1];
    const int tid = threadIdx.x;
    const int row_lane = tid / kLanes;
    const int col_lane = tid % kLanes;

    for (int item = tid; item < kTile * kTile; item += blockDim.x) {
        const int row = item / kTile;
        const int col = item % kTile;
        lhs[col][row] = first_row + row < n
                            ? matrix[(first_row + row) * n + offset + col]
                            : 0;
        rhs[col][row] = first_col + row < n
                            ? matrix[(first_col + row) * n + offset + col]
                            : 0;
    }
    __syncthreads();

    scalar_t result[kPatch][kPatch];
    #pragma unroll
    for (int i = 0; i < kPatch; ++i) {
        #pragma unroll
        for (int j = 0; j < kPatch; ++j) {
            result[i][j] = 0;
        }
    }
    #pragma unroll
    for (int inner = 0; inner < kTile; ++inner) {
        #pragma unroll
        for (int i = 0; i < kPatch; ++i) {
            const scalar_t left = lhs[inner][row_lane + kLanes * i];
            #pragma unroll
            for (int j = 0; j < kPatch; ++j) {
                result[i][j] =
                    subtract_product(result[i][j], left, rhs[inner][col_lane + kLanes * j]);
            }
        }
    }

    if constexpr (!Register) {
        if (tile == 0) {
            // The panel operands are no longer needed. Keep this updated
            // diagonal tile in shared memory until the factor is ready.
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < kPatch; ++i) {
                const int row = row_lane + kLanes * i;
                #pragma unroll
                for (int j = 0; j < kPatch; ++j) {
                    const int col = col_lane + kLanes * j;
                    if (first_row + row < n && col <= row) {
                        lhs[row][col] = matrix[(first_row + row) * n + first_col + col] + result[i][j];
                    }
                }
            }
            factor_staged<scalar_t, kTile>(lhs, matrix, next_info, n, min(kTile, n - first_row), first_row, 0);
            return;
        }
    }

    #pragma unroll
    for (int i = 0; i < kPatch; ++i) {
        const int row = first_row + row_lane + kLanes * i;
        #pragma unroll
        for (int j = 0; j < kPatch; ++j) {
            const int col = first_col + col_lane + kLanes * j;
            if (row < n && col <= row) {
                matrix[row * n + col] += result[i][j];
            }
        }
    }
    if constexpr (Register) {
        if (tile == 0) {
            __syncthreads();
            if (tid < kTile) {
                const int start = offset + kTile;
                auto* diag = matrix + start * n + start;
                factor_register_tile<scalar_t, kTile>(diag, diag, next_info, min(n - start, kTile), n, 1, n, start);
            }
        }
    }
}

struct PinnedStatus {
    int32_t* ptr = nullptr;
    int64_t capacity = 0;

    ~PinnedStatus() {
        if (ptr != nullptr) {
            cudaFreeHost(ptr);
        }
    }

    void ensure(int64_t count) {
        if (count <= capacity) {
            return;
        }
        if (ptr != nullptr) {
            C10_CUDA_CHECK(cudaFreeHost(ptr));
            ptr = nullptr;
        }
        C10_CUDA_CHECK(cudaHostAlloc(
            reinterpret_cast<void**>(&ptr), count * sizeof(int32_t), cudaHostAllocDefault));
        capacity = count;
    }
};

std::tuple<at::Tensor, at::Tensor> factor_impl(
    const at::Tensor& matrix, bool upper, bool* failed = nullptr) {
    TORCH_CHECK(matrix.is_cuda() && (matrix.scalar_type() == at::kFloat ||
                                   matrix.scalar_type() == at::kDouble),
                "expected an FP32 or FP64 CUDA/ROCm matrix");
    TORCH_CHECK(matrix.dim() >= 2, "expected matrices with at least two dimensions");
    const int64_t n64 = matrix.size(-1);
    TORCH_CHECK(n64 > 0 && n64 <= 2048 && matrix.size(-2) == n64,
                "expected square matrices of order 1 through 2048");
    const int n = static_cast<int>(n64);
    const int64_t batch64 = matrix.numel() / (n64 * n64);
    TORCH_CHECK(batch64 > 0 && batch64 <= 65536, "expected a nonempty batch of up to 65536 matrices");
    TORCH_CHECK(matrix.dim() == 2 || n <= 64, "orders above 64 must be unbatched");
    const bool contiguous = matrix.is_contiguous();
    TORCH_CHECK(contiguous || (matrix.dim() == 2 && matrix.stride(-2) == 1 &&
                              matrix.stride(-1) == n),
                "expected contiguous or column-major operands");
    const c10::cuda::CUDAGuard device_guard(matrix.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(matrix.get_device());
    at::Tensor output = at::empty(matrix.sizes(), matrix.options());
    const auto status_options = matrix.options().dtype(at::kInt);
    const int levels = (n + kTile - 1) / kTile;
    const bool blocked = n > 64;
#if defined(__HIP_PLATFORM_AMD__)
    constexpr bool register_diagonal = false;
    constexpr int subgroup_threads = 64;
    constexpr bool blackwell = false;
#else
    constexpr bool register_diagonal = true;
    constexpr int subgroup_threads = 32;
    const bool blackwell = at::cuda::getDeviceProperties(matrix.get_device())->major == 12;
#endif
    at::Tensor info = blocked ? at::empty({levels}, status_options)
        : at::empty(matrix.sizes().slice(0, matrix.dim() - 2), status_options);
    const int row_stride = matrix.stride(upper ? -1 : -2);
    const int col_stride = matrix.stride(upper ? -2 : -1);
    const int batch = static_cast<int>(batch64);

    AT_DISPATCH_FLOATING_TYPES(matrix.scalar_type(), "gptqmodel_cholesky", [&] {
        const auto* source = matrix.const_data_ptr<scalar_t>();
        auto* destination = output.mutable_data_ptr<scalar_t>();
        auto* status = info.mutable_data_ptr<int32_t>();
        if (n <= 8 || (blackwell && std::is_same_v<scalar_t, float> && n <= 32)) {
            const int width = n <= 8 ? 8 : n <= 16 ? 16 : 32;
            const int systems = subgroup_threads / width;
            const auto kernel = width == 8 ? cutlass_factor_subgroup<scalar_t, 8> : width == 16
                ? cutlass_factor_subgroup<scalar_t, 16> : cutlass_factor_subgroup<scalar_t, 32>;
            kernel<<<(batch + systems - 1) / systems, subgroup_threads, 0, stream>>>(
                source, destination, status, n, batch, row_stride, col_stride);
        } else if (n <= 16) {
            cutlass_factor_diagonal<scalar_t, 16><<<batch, 128, 0, stream>>>(
                source, destination, status, n, row_stride, col_stride);
        } else if (n <= 24) {
            cutlass_factor_diagonal<scalar_t, 24><<<batch, kThreads, 0, stream>>>(
                source, destination, status, n, row_stride, col_stride);
        } else if (n <= kTile) {
            cutlass_factor_diagonal<scalar_t, kTile><<<batch, kThreads, 0, stream>>>(
                source, destination, status, n, row_stride, col_stride);
        } else if (n <= 40) {
            cutlass_factor_diagonal<scalar_t, 40><<<batch, kThreads, 0, stream>>>(
                source, destination, status, n, row_stride, col_stride);
        } else if (n <= 48) {
            cutlass_factor_diagonal<scalar_t, 48><<<batch, kThreads, 0, stream>>>(
                source, destination, status, n, row_stride, col_stride);
        } else if (n <= 56) {
            cutlass_factor_diagonal<scalar_t, 56><<<batch, kThreads, 0, stream>>>(
                source, destination, status, n, row_stride, col_stride);
        } else if (n <= 64) {
            cutlass_factor_diagonal<scalar_t, 64><<<batch, kThreads, 0, stream>>>(
                source, destination, status, n, row_stride, col_stride);
        } else {
            cutlass_copy_and_factor<scalar_t, register_diagonal><<<dim3(levels, levels), kThreads, 0, stream>>>(
                source, destination, status, n, row_stride, col_stride);
            for (int level = 0; level + 1 < levels; ++level) {
                const int start = level * kTile;
                const int tiles = levels - level - 1;
                auto* level_status = status + level;
                cutlass_solve_panel<<<tiles, kTile, 0, stream>>>(destination, level_status, n, start);
                const int blocks = tiles * (tiles + 1) / 2;
                cutlass_update_trailing<scalar_t, register_diagonal><<<blocks, 64, 0, stream>>>(
                    destination, level_status, level_status + 1, n, start);
            }
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto factor = upper ? output.transpose(-1, -2) : output;
    auto status = blocked ? info.select(0, levels - 1) : info;
    if (failed != nullptr) {
        const int64_t count = status.numel();
        static thread_local PinnedStatus host;
        host.ensure(count);
        c10::cuda::memcpy_and_sync(
            host.ptr, status.const_data_ptr<int32_t>(), count * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream);
        *failed = std::any_of(host.ptr, host.ptr + count, [](int32_t value) { return value != 0; });
    }
    return {factor, status};
}

std::tuple<at::Tensor, at::Tensor> factor(const at::Tensor& matrix, bool upper) {
    return factor_impl(matrix, upper);
}

std::tuple<at::Tensor, at::Tensor, bool> factor_checked(const at::Tensor& matrix, bool upper) {
    bool failed = false;
    auto [result, info] = factor_impl(matrix, upper, &failed);
    return {result, info, failed};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module, pybind11::mod_gil_not_used()) {
    module.def("factor", &factor, pybind11::call_guard<pybind11::gil_scoped_release>());
    module.def("factor_checked", &factor_checked, pybind11::call_guard<pybind11::gil_scoped_release>());
}
