// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int diagonal_tile = 32;
constexpr int previous_tile = 64;

template <typename T>
__device__ T multiply_add(T x, T y, T value) {
    if constexpr (std::is_same_v<T, float>) return fmaf(x, y, value);
    return fma(x, y, value);
}

template <bool write_product, bool compact_status = false, typename T = float>
__global__ void invert_diagonal_tiles(
    const T* factor, T* output, int* info, int n, int row_stride, int col_stride) {
    __shared__ T lower[diagonal_tile][diagonal_tile + 1];
    __shared__ T solved[diagonal_tile][diagonal_tile + 1];
    const int base = blockIdx.x * diagonal_tile;
    const int width = min(diagonal_tile, n - base);
    const int lane = threadIdx.x;
    for (int position = lane; position < diagonal_tile * diagonal_tile; position += blockDim.x) {
        const int row = position / diagonal_tile;
        const int col = position % diagonal_tile;
        if (row < width && col <= row) {
            lower[row][col] = factor[(base + row) * row_stride + (base + col) * col_stride];
        }
    }
    __syncthreads();
    if constexpr (write_product || compact_status) {
        if (lane == 0) {
            int pivot = 0;
            for (int row = 0; row < width && pivot == 0; ++row) {
                if (lower[row][row] == 0.0f) {
                    pivot = base + row + 1;
                }
            }
            info[write_product ? 0 : blockIdx.x + 1] = pivot;
        }
    }
    if (lane < width) {
        if constexpr (!write_product && !compact_status) {
            if (lower[lane][lane] == 0.0f) {
                const int pivot = base + lane + 1;
                if (atomicCAS(info, 0, pivot) != 0) {
                    atomicMin(info, pivot);
                }
            }
        }
        // Each lane owns a column and reads only its own preceding results.
        for (int row = lane; row < width; ++row) {
            T value = row == lane ? 1.0f : 0.0f;
            for (int k = lane; k < row; ++k) {
                value = multiply_add(-lower[row][k], solved[k][lane], value);
            }
            solved[row][lane] = value / lower[row][row];
            if constexpr (!write_product) {
                output[(base + row) * n + base + lane] = solved[row][lane];
            }
        }
    }
    if constexpr (write_product) {
        __syncthreads();
        for (int position = lane; position < width * width; position += blockDim.x) {
            const int row = position / width;
            const int col = position % width;
            if (col <= row) {
                T value = 0.0f;
                for (int k = row; k < width; ++k) {
                    value = multiply_add(solved[k][row], solved[k][col], value);
                }
                output[row * n + col] = value;
                if (row != col) {
                    output[col * n + row] = value;
                }
            }
        }
    }
}

template <typename T>
__device__ T broadcast_pivot(T value, int lane) {
#ifdef USE_ROCM
    return __shfl(value, lane, 32);
#else
    return __shfl_sync(0xffffffff, value, lane, 32);
#endif
}

template <typename T, int tile, bool warp_columns>
__global__ void invert_small_factor(
    const T* factor, T* output, int* info, int n, int row_stride, int col_stride) {
    constexpr int lanes = 32;
    __shared__ T lower[tile][tile + 1];
    const int thread = threadIdx.x;
    const int first_row = thread % lanes;
    for (int position = thread; position < tile * tile; position += blockDim.x) {
        const int row = position / tile;
        const int col = position % tile;
        if (row < n && col <= row) {
            lower[row][col] = factor[row * row_stride + col * col_stride];
        }
    }
    __syncthreads();
    if (thread == 0) {
        int pivot = 0;
        for (int row = 0; row < n && pivot == 0; ++row) {
            if (lower[row][row] == T(0)) pivot = row + 1;
        }
        *info = pivot;
    }

    // Transpose L^-1 into the unused upper triangle of the shared factor.
    // Shifting by one column keeps even the diagonal disjoint from the input.
    if constexpr (!warp_columns) {
        if (thread < n) {
            for (int row = thread; row < n; ++row) {
                T value = row == thread ? T(1) : T(0);
                for (int k = thread; k < row; ++k) {
                    value = multiply_add(-lower[row][k], lower[thread][k + 1], value);
                }
                lower[thread][row + 1] = value / lower[row][row];
            }
        }
    } else {
        // A 32-lane group owns one column and broadcasts each solved pivot
        // to later rows, whose partial sums stay in registers.
        for (int col = thread / lanes; col < n; col += blockDim.x / lanes) {
            T first = first_row == col ? T(1) : T(0);
            T second = first_row + lanes == col ? T(1) : T(0);
            for (int k = col; k < min(n, lanes); ++k) {
                if (first_row == k) first /= lower[k][k];
                const T value = broadcast_pivot(first, k);
                if (first_row > k && first_row < n) first = multiply_add(-lower[first_row][k], value, first);
                if constexpr (tile > lanes) {
                    if (first_row + lanes < n) second = multiply_add(-lower[first_row + lanes][k], value, second);
                }
            }
            if (first_row >= col && first_row < n) lower[col][first_row + 1] = first;
            if constexpr (tile > lanes) {
                const int row = first_row + lanes;
                for (int k = max(col, lanes); k < n; ++k) {
                    if (row == k) second /= lower[k][k];
                    const T value = broadcast_pivot(second, k - lanes);
                    if (row > k && row < n) second = multiply_add(-lower[row][k], value, second);
                }
                if (row >= col && row < n) lower[col][row + 1] = second;
            }
        }
    }
    __syncthreads();
    for (int position = thread; position < tile * tile; position += blockDim.x) {
        const int row = position / tile;
        const int col = position % tile;
        if (row < n && col <= row) {
            T value = T(0);
            for (int k = row; k < n; ++k) {
                value = multiply_add(lower[row][k + 1], lower[col][k + 1], value);
            }
            output[row * n + col] = value;
            if (row != col) output[col * n + row] = value;
        }
    }
}

// Merge two 32-wide diagonal inverse tiles in one launch. Each block
// computes eight columns of -C^-1 B A^-1, staging the intermediate in shared memory.
template <bool partial>
__global__ void merge_diagonal_pair(
    const float* factor, float* inverse, int n, int row_stride, int col_stride) {
    constexpr int tile = diagonal_tile;
    constexpr int columns = 8;
    constexpr int threads = 128;
    __shared__ float a[tile][columns];
    __shared__ float b[tile][tile + 1];
    __shared__ float c[tile][tile + 1];
    __shared__ float right[tile][columns];
    const int lane = threadIdx.x;
    const int top = blockIdx.y * (2 * tile);
    const int bottom = top + tile;
    const int rows = partial ? min(tile, n - bottom) : tile;
    const int column_start = blockIdx.x * columns;
    for (int index = lane; index < tile * tile; index += threads) {
        const int row = index / tile;
        const int col = index % tile;
        b[row][col] = row < rows ? factor[(bottom + row) * row_stride + (top + col) * col_stride] : 0.0f;
        c[row][col] = row < rows && col <= row ? inverse[(bottom + row) * n + bottom + col] : 0.0f;
    }
    for (int index = lane; index < tile * columns; index += threads) {
        const int row = index / columns;
        const int col = index % columns;
        const int source_col = column_start + col;
        a[row][col] = source_col <= row ? inverse[(top + row) * n + top + source_col] : 0.0f;
    }
    __syncthreads();
    for (int index = lane; index < tile * columns; index += threads) {
        const int row = index / columns;
        const int col = index % columns;
        float value = 0.0f;
        #pragma unroll
        for (int k = 0; k < tile; ++k) {
            value = fmaf(b[row][k], a[k][col], value);
        }
        right[row][col] = value;
    }
    __syncthreads();
    for (int index = lane; index < tile * columns; index += threads) {
        const int row = index / columns;
        const int col = index % columns;
        float value = 0.0f;
        #pragma unroll
        for (int k = 0; k < tile; ++k) {
            value = fmaf(c[row][k], right[k][col], value);
        }
        if (row < rows) inverse[(bottom + row) * n + top + column_start + col] = -value;
    }
}

enum class Product { right, left, gram };

// The inverse workspace is row-major. Vector loads are used only
// for an aligned full span inside its initialized lower triangle.
__device__ float4 load_gram_columns(const float* inverse, int n, int k, int col) {
    if (k >= n || col > k) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* row = inverse + k * n + col;
    if (k >= col + 3) return *reinterpret_cast<const float4*>(row);
    return make_float4(row[0], k >= col + 1 ? row[1] : 0.0f,
                       k >= col + 2 ? row[2] : 0.0f, 0.0f);
}

template <Product kind, bool compact_status = false, int depth_tile = 16,
          int product_tile = 64, int thread_tile = 4, bool vectorized_gram = false>
__global__ void multiply_tiles(
    const float* factor,
    const float* inverse,
    const float* temporary,
    float* output,
    int n,
    int half,
    int row_stride,
    int col_stride,
    int* info) {
    constexpr int threads_per_axis = product_tile / thread_tile;
    constexpr int product_threads = threads_per_axis * threads_per_axis;
    __shared__ float a_tile[depth_tile][product_tile + 1];
    __shared__ float b_tile[depth_tile][product_tile];
    const int lane = threadIdx.x;
    const int local_col = (lane % threads_per_axis) * thread_tile;
    const int local_row = (lane / threads_per_axis) * thread_tile;
    const int top = blockIdx.z * 2 * half;
    const int bottom = top + half;
    int tile_row = blockIdx.y;
    int tile_col = blockIdx.x;
    if constexpr (kind == Product::gram) {
        const int tile = blockIdx.x;
        tile_row = static_cast<int>((sqrtf(8.0f * tile + 1.0f) - 1.0f) * 0.5f);
        tile_col = tile - tile_row * (tile_row + 1) / 2;
    }
    const int row_begin = tile_row * product_tile;
    const int col_begin = tile_col * product_tile;
    int rows = min(half, n - bottom);
    int cols = half;
    int depth = kind == Product::right ? half : rows;
    int first_k = 0;

    if constexpr (kind == Product::gram) {
        rows = n;
        cols = n;
        depth = n;
        // All inverse elements above the diagonal are structurally zero.
        first_k = row_begin / previous_tile * previous_tile;
    } else if (row_begin >= rows) {
        return;
    } else if constexpr (kind == Product::right) {
        first_k = col_begin / previous_tile * previous_tile;
    } else {
        depth = min(depth, (row_begin / previous_tile + 1) * previous_tile);
    }

    // Bound the accumulation length before adding a partial dot product to
    // the full reduction. A single accumulator drifts on long Gram diagonals.
    constexpr int sum_chunk = 128;
    float sum[thread_tile][thread_tile] = {};
    float partial[thread_tile][thread_tile] = {};
    for (int k_base = first_k; k_base < depth; k_base += depth_tile) {
        if constexpr (vectorized_gram) {
            static_assert(kind == Product::gram && thread_tile == 4);
            constexpr int vectors_per_row = product_tile / 4;
            #pragma unroll
            for (int index = lane; index < depth_tile * vectors_per_row; index += product_threads) {
                const int inner = index / vectors_per_row;
                const int col = (index % vectors_per_row) * 4;
                const int k = k_base + inner;
                const float4 a = load_gram_columns(inverse, n, k, row_begin + col);
                const float4 b = row_begin == col_begin ? a : load_gram_columns(inverse, n, k, col_begin + col);
                a_tile[inner][col] = a.x;
                a_tile[inner][col + 1] = a.y;
                a_tile[inner][col + 2] = a.z;
                a_tile[inner][col + 3] = a.w;
                const int swap = depth_tile == 32 ? col / 32 : 0;
                b_tile[inner][col ^ swap] = b.x;
                b_tile[inner][(col + 1) ^ swap] = b.y;
                b_tile[inner][(col + 2) ^ swap] = b.z;
                b_tile[inner][(col + 3) ^ swap] = b.w;
            }
        } else {
            #pragma unroll
            for (int index = lane; index < depth_tile * product_tile; index += product_threads) {
                int load_row = index / depth_tile;
                int load_depth = index % depth_tile;
                if constexpr (kind != Product::right) {
                    load_row = index % product_tile;
                    load_depth = index / product_tile;
                } else if (row_stride == 1) {
                    load_row = index % product_tile;
                    load_depth = index / product_tile;
                }
                const int row = row_begin + load_row;
                const int k = k_base + load_depth;
                float a = 0.0f;
                if (row < rows && k < depth) {
                    if constexpr (kind == Product::right) {
                        a = factor[(bottom + row) * row_stride + (top + k) * col_stride];
                    } else if constexpr (kind == Product::left) {
                        if (row >= k) {
                            a = inverse[(bottom + row) * n + bottom + k];
                        }
                    } else if (k >= row) {
                        a = inverse[k * n + row];
                    }
                }
                a_tile[load_depth][load_row] = a;

                const int k_b = k_base + index / product_tile;
                const int col = col_begin + index % product_tile;
                float b = 0.0f;
                if (col < cols && k_b < depth) {
                    if constexpr (kind == Product::left) {
                        b = temporary[(blockIdx.z * half + k_b) * half + col];
                    } else if (k_b >= col) {
                        if constexpr (kind == Product::right) {
                            b = inverse[(top + k_b) * n + top + col];
                        } else {
                            b = inverse[k_b * n + col];
                        }
                    }
                }
                const int local_b_col = index % product_tile;
                // The deeper RDNA 4 variant spreads the two 32-column halves
                // across different banks for reads from four-column thread tiles.
                const int shared_col = depth_tile == 32 ? local_b_col ^ (local_b_col / 32) : local_b_col;
                b_tile[index / product_tile][shared_col] = b;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < depth_tile; ++k) {
            #pragma unroll
            for (int i = 0; i < thread_tile; ++i) {
                #pragma unroll
                for (int j = 0; j < thread_tile; ++j) {
                    const int col = local_col + j;
                    const int shared_col = depth_tile == 32 ? col ^ (col / 32) : col;
                    partial[i][j] = fmaf(a_tile[k][local_row + i], b_tile[k][shared_col], partial[i][j]);
                }
            }
        }
        __syncthreads();
        if ((k_base + depth_tile) % sum_chunk == 0 || k_base + depth_tile >= depth) {
            #pragma unroll
            for (int i = 0; i < thread_tile; ++i) {
                #pragma unroll
                for (int j = 0; j < thread_tile; ++j) {
                    sum[i][j] += partial[i][j];
                    partial[i][j] = 0.0f;
                }
            }
        }
    }
    if constexpr (vectorized_gram) {
        const int row = row_begin + local_row;
        const int col = col_begin + local_col;
        if (row_begin > col_begin && row + 3 < n && col + 3 < n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<float4*>(output + (row + i) * n + col) =
                    make_float4(sum[i][0], sum[i][1], sum[i][2], sum[i][3]);
                *reinterpret_cast<float4*>(output + (col + i) * n + row) =
                    make_float4(sum[0][i], sum[1][i], sum[2][i], sum[3][i]);
            }
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < thread_tile; ++i) {
        const int row = row_begin + local_row + i;
        #pragma unroll
        for (int j = 0; j < thread_tile; ++j) {
            const int col = col_begin + local_col + j;
            if (row < rows && col < cols) {
                if constexpr (kind == Product::gram) {
                    if (col <= row) {
                        output[row * n + col] = sum[i][j];
                        if (row != col) {
                            output[col * n + row] = sum[i][j];
                        }
                    }
                } else if constexpr (kind == Product::right) {
                    output[(blockIdx.z * half + row) * half + col] = sum[i][j];
                } else {
                    output[(bottom + row) * n + top + col] = -sum[i][j];
                }
            }
        }
    }
    if constexpr (kind == Product::gram && compact_status) {
        if (lane == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
            const int tile_count = (n + diagonal_tile - 1) / diagonal_tile;
            int pivot = 0;
            for (int tile = 1; tile <= tile_count && pivot == 0; ++tile) {
                pivot = info[tile];
            }
            info[0] = pivot;
        }
    }
}

bool dense_square_storage(const at::Tensor& matrix) {
    return matrix.layout() == at::kStrided &&
        (matrix.is_contiguous() || (matrix.stride(0) == 1 && matrix.stride(1) == matrix.size(0)));
}

std::tuple<at::Tensor, at::Tensor> cholesky_inverse(
    const at::Tensor& factor, bool upper, const std::optional<at::Tensor>& out) {
    TORCH_CHECK(factor.is_cuda() && factor.dim() == 2 && !factor.is_neg() &&
                    (factor.scalar_type() == at::kFloat || factor.scalar_type() == at::kDouble),
                "cholesky_inverse requires a square FP32 or FP64 CUDA or HIP factor");
    TORCH_CHECK(factor.size(0) == factor.size(1) && factor.size(0) > 0 && factor.size(0) <= 8192,
                "unsupported cholesky_inverse dimension");
    TORCH_CHECK(dense_square_storage(factor),
                "cholesky_inverse requires a contiguous or transposed contiguous factor");
    const c10::cuda::CUDAGuard device_guard(factor.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int n = factor.size(0);
    TORCH_CHECK(n <= 64 || factor.scalar_type() == at::kFloat,
                "orders above 64 require FP32 factors");
    const int row_stride = factor.stride(upper ? 1 : 0);
    const int col_stride = factor.stride(upper ? 0 : 1);
    if (out) {
        TORCH_CHECK(out->device() == factor.device() && out->scalar_type() == factor.scalar_type() &&
                        out->sizes() == factor.sizes() &&
                        dense_square_storage(*out) && !out->is_neg(),
                    "out must match the factor's dtype, size and device");
    }
    const auto options = factor.options();
    auto product = out ? *out : at::empty_strided({n, n}, {1, n}, options);
    if (n <= 2 * diagonal_tile) {
        auto info = at::empty({}, options.dtype(at::kInt));
        AT_DISPATCH_FLOATING_TYPES(factor.scalar_type(), "cholesky_inverse_small", [&] {
            const auto* src = factor.const_data_ptr<scalar_t>();
            auto* dst = product.mutable_data_ptr<scalar_t>();
            auto* status = info.data_ptr<int>();
#ifdef USE_ROCM
            constexpr bool parallel_columns = true;
            const bool use_original_small_tile = n <= 16;
#else
            constexpr bool parallel_columns = std::is_same_v<scalar_t, float>;
            const bool use_original_small_tile = n <= diagonal_tile;
#endif
            if (use_original_small_tile) {
                invert_diagonal_tiles<true, false, scalar_t><<<1, 128, 0, stream>>>(
                    src, dst, status, n, row_stride, col_stride);
            } else if (n <= 32) {
                invert_small_factor<scalar_t, 32, parallel_columns><<<1, 1024, 0, stream>>>(
                    src, dst, status, n, row_stride, col_stride);
            } else {
                invert_small_factor<scalar_t, 64, parallel_columns><<<1, parallel_columns ? 1024 : 256, 0, stream>>>(
                    src, dst, status, n, row_stride, col_stride);
            }
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {product, info};
    }
    auto* product_data = product.data_ptr<float>();
    const auto* source = factor.data_ptr<float>();

    const int tile_count = (n + diagonal_tile - 1) / diagonal_tile;
    bool compact = n <= 1024;
#ifndef USE_ROCM
    // These intermediate widths did better with separate launches on Ada.
    compact = compact && n != 320 && n != 384;
#endif
    auto info = compact ? at::empty({tile_count + 1}, options.dtype(at::kInt)) :
        at::zeros({}, options.dtype(at::kInt));
    auto inverse = at::empty({n, n}, options);
    auto* inverse_data = inverse.data_ptr<float>();
    const auto invert = compact ? invert_diagonal_tiles<false, true> : invert_diagonal_tiles<false>;
    invert<<<tile_count, 128, 0, stream>>>(
        source, inverse_data, info.data_ptr<int>(), n, row_stride, col_stride);
    int first_half = diagonal_tile;
    if (compact) {
        first_half *= 2;
        const bool partial = n % first_half > diagonal_tile;
        const dim3 merge_grid(diagonal_tile / 8, n / first_half + partial);
        const auto merge = partial ? merge_diagonal_pair<true> : merge_diagonal_pair<false>;
        merge<<<merge_grid, 128, 0, stream>>>(source, inverse_data, n, row_stride, col_stride);
    }
#ifdef USE_ROCM
    const bool narrow_tiles = n <= 1152;
    const bool deeper_merge = (1536 <= n && n <= 3072) || n >= 3584;
    const bool deeper_gram = !narrow_tiles;
#else
    const bool narrow_tiles = n <= 1280;
    constexpr bool deeper_merge = false;
    constexpr bool deeper_gram = false;
#endif
    // More independent blocks cover the small and intermediate matrices.
    // The wide path amortizes global reads when there is work for every SM.
    const int tile = narrow_tiles ? 32 : previous_tile;
    constexpr int product_threads = 256;
    const bool vectorized = n % 4 == 0 && reinterpret_cast<uintptr_t>(product_data) % alignof(float4) == 0;
    auto multiply_right = deeper_merge ? multiply_tiles<Product::right, false, 32> :
        multiply_tiles<Product::right>;
    auto multiply_left = deeper_merge ? multiply_tiles<Product::left, false, 32> :
        multiply_tiles<Product::left>;
    auto gram = compact ? multiply_tiles<Product::gram, true> : multiply_tiles<Product::gram>;
    if (narrow_tiles) {
        multiply_right = multiply_tiles<Product::right, false, 16, 32, 2>;
        multiply_left = multiply_tiles<Product::left, false, 16, 32, 2>;
        gram = compact ? multiply_tiles<Product::gram, true, 16, 32, 2> :
            multiply_tiles<Product::gram, false, 16, 32, 2>;
    } else if (deeper_gram) {
        gram = vectorized ? multiply_tiles<Product::gram, false, 32, 64, 4, true> :
            multiply_tiles<Product::gram, false, 32>;
    } else if (vectorized) {
        gram = multiply_tiles<Product::gram, false, 16, 64, 4, true>;
    }
    if (first_half < n) {
        // Each level stores only the rectangular right-product tiles, packed
        // by block pair. Reuse the largest such buffer across all levels.
        int64_t scratch_elements = 0;
        for (int half = first_half; half < n; half *= 2) {
            const int pairs = (n + half - 1) / (2 * half);
            const int rows = (pairs - 1) * half + std::min(half, n - (2 * pairs - 1) * half);
            scratch_elements = std::max(scratch_elements, static_cast<int64_t>(rows) * half);
        }
        auto temporary = at::empty({scratch_elements}, options);
        auto* scratch = temporary.data_ptr<float>();
        // [A 0; B C]^-1 = [A^-1, 0; -C^-1 B A^-1, C^-1]. Each level
        // combines disjoint pairs of diagonal blocks with two tiled products.
        for (int half = first_half; half < n; half *= 2) {
            const int tiles = (std::min(half, n - half) + tile - 1) / tile;
            const int column_tiles = (half + tile - 1) / tile;
            const int pairs = (n + half - 1) / (2 * half);
            const dim3 grid(column_tiles, tiles, pairs);
            multiply_right<<<grid, product_threads, 0, stream>>>(
                source, inverse_data, nullptr, scratch, n, half, row_stride, col_stride, nullptr);
            multiply_left<<<grid, product_threads, 0, stream>>>(
                nullptr, inverse_data, scratch, inverse_data, n, half, 0, 0, nullptr);
        }
    }
    const int tiles = (n + tile - 1) / tile;
    gram<<<tiles * (tiles + 1) / 2, product_threads, 0, stream>>>(
        nullptr, inverse_data, nullptr, product_data, n, 0, 0, 0, info.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {product, compact ? info.select(0, 0) : info};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("cholesky_inverse", &cholesky_inverse);
}
