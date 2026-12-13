// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>

namespace {

constexpr int diagonal_tile = 32;
constexpr int product_tile = 64;
constexpr int thread_tile = 4;
constexpr int threads_per_axis = product_tile / thread_tile;
constexpr int product_threads = threads_per_axis * threads_per_axis;

template <bool write_product, bool compact_status = false>
__global__ void invert_diagonal_tiles(
    const float* factor, float* output, int* info, int n, int row_stride, int col_stride) {
    __shared__ float lower[diagonal_tile][diagonal_tile + 1];
    __shared__ float solved[diagonal_tile][diagonal_tile + 1];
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
            float value = row == lane ? 1.0f : 0.0f;
            for (int k = lane; k < row; ++k) {
                value = fmaf(-lower[row][k], solved[k][lane], value);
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
                float value = 0.0f;
                for (int k = row; k < width; ++k) {
                    value = fmaf(solved[k][row], solved[k][col], value);
                }
                output[row * n + col] = value;
                if (row != col) {
                    output[col * n + row] = value;
                }
            }
        }
    }
}

// Merge two 32-wide diagonal inverse tiles in one launch. Each block
// computes eight columns of -C^-1 B A^-1, staging the intermediate in shared memory.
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
    const int column_start = blockIdx.x * columns;
    for (int index = lane; index < tile * tile; index += threads) {
        const int row = index / tile;
        const int col = index % tile;
        b[row][col] = factor[(bottom + row) * row_stride + (top + col) * col_stride];
        c[row][col] = col <= row ? inverse[(bottom + row) * n + bottom + col] : 0.0f;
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
        inverse[(bottom + row) * n + top + column_start + col] = -value;
    }
}

enum class Product { right, left, gram };

template <Product kind, bool compact_status = false, int depth_tile = 16, bool packed_scratch = true>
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
    __shared__ float a_tile[depth_tile][product_tile + 1];
    __shared__ float b_tile[depth_tile][product_tile];
    const int lane = threadIdx.x;
    const int local_col = (lane % threads_per_axis) * thread_tile;
    const int local_row = (lane / threads_per_axis) * thread_tile;
    const int top = blockIdx.z * 2 * half;
    const int bottom = top + half;
    const int row_begin = blockIdx.y * product_tile;
    const int col_begin = blockIdx.x * product_tile;
    int rows = min(half, n - bottom);
    int cols = half;
    int depth = kind == Product::right ? half : rows;
    int first_k = 0;

    if constexpr (kind == Product::gram) {
        if (col_begin > row_begin) {
            return;
        }
        rows = n;
        cols = n;
        depth = n;
        // All inverse elements above the diagonal are structurally zero.
        first_k = row_begin;
    } else if (row_begin >= rows) {
        return;
    } else if constexpr (kind == Product::right) {
        first_k = col_begin;
    } else {
        depth = min(depth, row_begin + product_tile);
    }

    // Bound the accumulation length before adding a partial dot product to
    // the full reduction. A single accumulator drifts on long Gram diagonals.
    constexpr int sum_chunk = 128;
    float sum[thread_tile][thread_tile] = {};
    float partial[thread_tile][thread_tile] = {};
    for (int k_base = first_k; k_base < depth; k_base += depth_tile) {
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
                    if constexpr (packed_scratch) {
                        b = temporary[(blockIdx.z * half + k_b) * half + col];
                    } else {
                        b = temporary[(bottom + k_b) * n + top + col];
                    }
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
                    if constexpr (packed_scratch) {
                        output[(blockIdx.z * half + row) * half + col] = sum[i][j];
                    } else {
                        output[(bottom + row) * n + top + col] = sum[i][j];
                    }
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

std::tuple<at::Tensor, at::Tensor> cholesky_inverse(
    const at::Tensor& factor, bool upper, const std::optional<at::Tensor>& out) {
    TORCH_CHECK(factor.is_cuda() && factor.scalar_type() == at::kFloat && factor.dim() == 2 &&
                    !factor.is_neg(),
                "cholesky_inverse requires a square FP32 CUDA or HIP factor");
    TORCH_CHECK(factor.size(0) == factor.size(1) && factor.size(0) > 0 && factor.size(0) <= 8192,
                "unsupported cholesky_inverse dimension");
    TORCH_CHECK(factor.is_contiguous() || factor.transpose(0, 1).is_contiguous(),
                "cholesky_inverse requires a contiguous or transposed contiguous factor");
    const c10::cuda::CUDAGuard device_guard(factor.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const int n = factor.size(0);
    const int row_stride = factor.stride(upper ? 1 : 0);
    const int col_stride = factor.stride(upper ? 0 : 1);
    if (out) {
        TORCH_CHECK(out->device() == factor.device() && out->scalar_type() == at::kFloat &&
                        out->sizes() == factor.sizes() &&
                        (out->is_contiguous() || out->transpose(0, 1).is_contiguous()) && !out->is_neg(),
                    "out must be an FP32 matrix matching the factor's size and device");
    }
    const auto options = factor.options();
    auto product = out ? *out : at::empty({n, n}, options).transpose(0, 1);
    auto* product_data = product.data_ptr<float>();
    const auto* source = factor.data_ptr<float>();
    if (n <= diagonal_tile) {
        auto info = at::empty({}, options.dtype(at::kInt));
        invert_diagonal_tiles<true><<<1, 128, 0, stream>>>(
            source, product_data, info.data_ptr<int>(), n, row_stride, col_stride);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {product, info};
    }

    const int tile_count = (n + diagonal_tile - 1) / diagonal_tile;
    bool compact = n >= 256 && n <= 1024 && n % (2 * diagonal_tile) == 0;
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
        const dim3 merge_grid(diagonal_tile / 8, n / (2 * diagonal_tile));
        merge_diagonal_pair<<<merge_grid, 128, 0, stream>>>(
            source, inverse_data, n, row_stride, col_stride);
        first_half *= 2;
    }
    auto multiply_right = multiply_tiles<Product::right>;
    auto multiply_left = multiply_tiles<Product::left>;
    auto gram = compact ? multiply_tiles<Product::gram, true> : multiply_tiles<Product::gram>;
#ifdef USE_ROCM
    const bool packed_scratch = n < 3584 || n >= 6144;
    if (!packed_scratch) {
        multiply_right = multiply_tiles<Product::right, false, 16, false>;
        multiply_left = multiply_tiles<Product::left, false, 16, false>;
    }
    if (n >= 1536 && n <= 3072) {
        multiply_right = multiply_tiles<Product::right, false, 32>;
        multiply_left = multiply_tiles<Product::left, false, 32>;
        gram = multiply_tiles<Product::gram, false, 32>;
    }
#else
    constexpr bool packed_scratch = true;
#endif
    if (first_half < n) {
        // Each level stores only the rectangular right-product tiles, packed
        // by block pair. Reuse the largest such buffer across all levels.
        int64_t scratch_elements = 0;
        if (packed_scratch) {
            for (int half = first_half; half < n; half *= 2) {
                const int pairs = (n + half - 1) / (2 * half);
                const int rows = (pairs - 1) * half + std::min(half, n - (2 * pairs - 1) * half);
                scratch_elements = std::max(scratch_elements, static_cast<int64_t>(rows) * half);
            }
        } else {
            // Dense scratch benchmarked faster in this RDNA 4 order range.
            scratch_elements = static_cast<int64_t>(n) * n;
        }
        auto temporary = at::empty({scratch_elements}, options);
        auto* scratch = temporary.data_ptr<float>();
        // [A 0; B C]^-1 = [A^-1, 0; -C^-1 B A^-1, C^-1]. Each level
        // combines disjoint pairs of diagonal blocks with two tiled products.
        for (int half = first_half; half < n; half *= 2) {
            const int tiles = (std::min(half, n - half) + product_tile - 1) / product_tile;
            const int column_tiles = (half + product_tile - 1) / product_tile;
            const int pairs = (n + half - 1) / (2 * half);
            const dim3 grid(column_tiles, tiles, pairs);
            multiply_right<<<grid, product_threads, 0, stream>>>(
                source, inverse_data, nullptr, scratch, n, half, row_stride, col_stride, nullptr);
            multiply_left<<<grid, product_threads, 0, stream>>>(
                nullptr, inverse_data, scratch, inverse_data, n, half, 0, 0, nullptr);
        }
    }
    const int tiles = (n + product_tile - 1) / product_tile;
    gram<<<dim3(tiles, tiles), product_threads, 0, stream>>>(
        nullptr, inverse_data, nullptr, product_data, n, 0, 0, 0, info.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {product, compact ? info.select(0, 0) : info};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("cholesky_inverse", &cholesky_inverse);
}
