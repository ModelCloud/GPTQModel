// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace {

constexpr int diagonal_tile = 32;
constexpr int previous_tile = 64;

template <typename T>
__device__ T multiply_add(T x, T y, T value) {
    if constexpr (std::is_same_v<T, float>) return fmaf(x, y, value);
    return fma(x, y, value);
}

// Move a column-major lower-triangular factor into row-major storage in place.
// The factor occupies the upper half of the row-major address space while the
// destination lower half is free, so every thread reads and writes disjoint
// addresses.
template <typename T>
__global__ void cutlass_transpose_lower_inplace(T* data, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < n && col < row) {
        data[row * n + col] = data[col * n + row];
    }
}

template <bool write_product, bool compact_status = false, typename T = float, bool batched = false>
__global__ void cutlass_invert_diagonal_tiles(
    const T* factor, T* output, int* info, int n, int row_stride, int col_stride,
    int64_t batch_stride = 0, int64_t output_batch_stride = 0) {
    __shared__ T lower[diagonal_tile][diagonal_tile + 1];
    __shared__ T solved[diagonal_tile][diagonal_tile + 1];
    __shared__ T inverse_diagonal[diagonal_tile];
    const int matrix = batched ? static_cast<int>(blockIdx.x) : 0;
    const int base = batched ? 0 : blockIdx.x * diagonal_tile;
    const int width = min(diagonal_tile, n - base);
    const int64_t input_base = static_cast<int64_t>(matrix) * batch_stride;
    const int64_t output_base = static_cast<int64_t>(matrix) * output_batch_stride;
    const int lane = threadIdx.x;
    if (width == diagonal_tile) {
        for (int position = lane; position < diagonal_tile * diagonal_tile; position += blockDim.x) {
            const int row = position / diagonal_tile;
            const int col = position % diagonal_tile;
            if (col <= row) {
                lower[row][col] = factor[input_base + (base + row) * row_stride + (base + col) * col_stride];
            }
        }
    } else {
        for (int position = lane; position < width * width; position += blockDim.x) {
            const int row = position / width;
            const int col = position % width;
            if (col <= row) {
                lower[row][col] = factor[input_base + (base + row) * row_stride + (base + col) * col_stride];
            }
        }
    }
    __syncthreads();
    if (lane < width) {
        inverse_diagonal[lane] = T(1) / lower[lane][lane];
    }
    if constexpr (write_product || compact_status) {
        if (lane == 0) {
            int pivot = 0;
            for (int row = 0; row < width && pivot == 0; ++row) {
                if (lower[row][row] == 0.0f) {
                    pivot = base + row + 1;
                }
            }
            if constexpr (batched) {
                if (pivot != 0) {
                    atomicMin(info, (matrix + 1) * (n + 1) + pivot);
                }
            } else {
                info[write_product ? 0 : blockIdx.x + 1] = pivot;
            }
        }
    }
    __syncthreads();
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
            T s0 = T(0);
            T s1 = T(0);
            T s2 = T(0);
            T s3 = T(0);
            int k = lane;
            for (; k + 3 < row; k += 4) {
                s0 = multiply_add(-lower[row][k], solved[k][lane], s0);
                s1 = multiply_add(-lower[row][k + 1], solved[k + 1][lane], s1);
                s2 = multiply_add(-lower[row][k + 2], solved[k + 2][lane], s2);
                s3 = multiply_add(-lower[row][k + 3], solved[k + 3][lane], s3);
            }
            T value = row == lane ? T(1) : T(0);
            value += (s0 + s1) + (s2 + s3);
            for (; k < row; ++k) {
                value = multiply_add(-lower[row][k], solved[k][lane], value);
            }
            solved[row][lane] = value * inverse_diagonal[row];
            if constexpr (!write_product) {
                output[output_base + (base + row) * n + base + lane] = solved[row][lane];
            }
        }
    }
    if constexpr (write_product) {
        __syncthreads();
        for (int position = lane; position < width * width; position += blockDim.x) {
            const int row = position / width;
            const int col = position % width;
            if (col <= row) {
                T s0 = T(0);
                T s1 = T(0);
                T s2 = T(0);
                T s3 = T(0);
                int k = row;
                for (; k + 3 < width; k += 4) {
                    s0 = multiply_add(solved[k][row], solved[k][col], s0);
                    s1 = multiply_add(solved[k + 1][row], solved[k + 1][col], s1);
                    s2 = multiply_add(solved[k + 2][row], solved[k + 2][col], s2);
                    s3 = multiply_add(solved[k + 3][row], solved[k + 3][col], s3);
                }
                T value = (s0 + s1) + (s2 + s3);
                for (; k < width; ++k) {
                    value = multiply_add(solved[k][row], solved[k][col], value);
                }
                output[output_base + row * n + col] = value;
                if (row != col) {
                    output[output_base + col * n + row] = value;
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

template <typename T, int tile, bool warp_columns, bool batched = false>
__global__ void cutlass_invert_small_factor(
    const T* factor, T* output, int* info, int n, int row_stride, int col_stride,
    int64_t batch_stride = 0, int64_t output_batch_stride = 0) {
    constexpr int lanes = 32;
    __shared__ T lower[tile][tile + 1];
    __shared__ T inverse_diagonal[tile];
    const int thread = threadIdx.x;
    const int first_row = thread % lanes;
    const int matrix = batched ? static_cast<int>(blockIdx.x) : 0;
    const int64_t input_base = static_cast<int64_t>(matrix) * batch_stride;
    const int64_t output_base = static_cast<int64_t>(
        batched ? matrix : 0) * output_batch_stride;
    if (n == tile) {
        for (int position = thread; position < tile * tile; position += blockDim.x) {
            const int row = position / tile;
            const int col = position % tile;
            if (col <= row) {
                lower[row][col] = factor[input_base + row * row_stride + col * col_stride];
            }
        }
    } else {
        for (int position = thread; position < n * n; position += blockDim.x) {
            const int row = position / n;
            const int col = position % n;
            if (col <= row) {
                lower[row][col] = factor[input_base + row * row_stride + col * col_stride];
            }
        }
    }
    __syncthreads();
    if (thread < n) {
        inverse_diagonal[thread] = T(1) / lower[thread][thread];
    }
    __syncthreads();
    if (thread == 0) {
        int pivot = 0;
        for (int row = 0; row < n && pivot == 0; ++row) {
            if (lower[row][row] == T(0)) pivot = row + 1;
        }
        if constexpr (batched) {
            if (pivot != 0) {
                atomicMin(info, (matrix + 1) * (n + 1) + pivot);
            }
        } else {
            *info = pivot;
        }
    }

    // Transpose L^-1 into the unused upper triangle of the shared factor.
    // Shifting by one column keeps even the diagonal disjoint from the input.
    if constexpr (!warp_columns) {
        if (thread < n) {
            for (int row = thread; row < n; ++row) {
                T s0 = T(0);
                T s1 = T(0);
                T s2 = T(0);
                T s3 = T(0);
                int k = thread;
                for (; k + 3 < row; k += 4) {
                    s0 = multiply_add(-lower[row][k], lower[thread][k + 1], s0);
                    s1 = multiply_add(-lower[row][k + 1], lower[thread][k + 2], s1);
                    s2 = multiply_add(-lower[row][k + 2], lower[thread][k + 3], s2);
                    s3 = multiply_add(-lower[row][k + 3], lower[thread][k + 4], s3);
                }
                T value = row == thread ? T(1) : T(0);
                value += (s0 + s1) + (s2 + s3);
                for (; k < row; ++k) {
                    value = multiply_add(-lower[row][k], lower[thread][k + 1], value);
                }
                lower[thread][row + 1] = value * inverse_diagonal[row];
            }
        }
    } else {
        // A 32-lane group owns one column and broadcasts each solved pivot
        // to later rows, whose partial sums stay in registers.
        for (int col = thread / lanes; col < n; col += blockDim.x / lanes) {
            T first = first_row == col ? T(1) : T(0);
            T second = first_row + lanes == col ? T(1) : T(0);
            for (int k = col; k < min(n, lanes); ++k) {
                if (first_row == k) first *= inverse_diagonal[k];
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
                    if (row == k) second *= inverse_diagonal[k];
                    const T value = broadcast_pivot(second, k - lanes);
                    if (row > k && row < n) second = multiply_add(-lower[row][k], value, second);
                }
                if (row >= col && row < n) lower[col][row + 1] = second;
            }
        }
    }
    __syncthreads();
    auto write_gram = [&](int row, int col) {
        T s0 = T(0);
        T s1 = T(0);
        T s2 = T(0);
        T s3 = T(0);
        int k = row;
        for (; k + 3 < n; k += 4) {
            s0 = multiply_add(lower[row][k + 1], lower[col][k + 1], s0);
            s1 = multiply_add(lower[row][k + 2], lower[col][k + 2], s1);
            s2 = multiply_add(lower[row][k + 3], lower[col][k + 3], s2);
            s3 = multiply_add(lower[row][k + 4], lower[col][k + 4], s3);
        }
        T value = (s0 + s1) + (s2 + s3);
        for (; k < n; ++k) {
            value = multiply_add(lower[row][k + 1], lower[col][k + 1], value);
        }
        output[output_base + row * n + col] = value;
        if (row != col) output[output_base + col * n + row] = value;
    };
    if (n == tile) {
        for (int position = thread; position < tile * tile; position += blockDim.x) {
            const int row = position / tile;
            const int col = position % tile;
            if (col <= row) write_gram(row, col);
        }
    } else {
        const int elements = n * n;
        for (int position = thread; position < elements; position += blockDim.x) {
            const int row = position / n;
            const int col = position % n;
            if (col <= row) write_gram(row, col);
        }
    }
}

// Merge two 32-wide diagonal inverse tiles in one launch. Each block
// computes eight columns of -C^-1 B A^-1, staging the intermediate in shared memory.
template <typename T, bool partial>
__global__ void cutlass_merge_diagonal_pair(
    const T* factor, T* inverse, int n, int row_stride, int col_stride) {
    constexpr int tile = diagonal_tile;
    constexpr int columns = 8;
    constexpr int threads = 128;
    __shared__ T a[tile][columns];
    __shared__ T b[tile][tile + 1];
    __shared__ T c[tile][tile + 1];
    __shared__ T right[tile][columns];
    const int lane = threadIdx.x;
    const int top = blockIdx.y * (2 * tile);
    const int bottom = top + tile;
    const int rows = partial ? min(tile, n - bottom) : tile;
    const int column_start = blockIdx.x * columns;
    for (int index = lane; index < tile * tile; index += threads) {
        const int row = index / tile;
        const int col = index % tile;
        b[row][col] = row < rows ? factor[(bottom + row) * row_stride + (top + col) * col_stride] : T(0);
        c[row][col] = row < rows && col <= row ? inverse[(bottom + row) * n + bottom + col] : T(0);
    }
    for (int index = lane; index < tile * columns; index += threads) {
        const int row = index / columns;
        const int col = index % columns;
        const int source_col = column_start + col;
        a[row][col] = source_col <= row ? inverse[(top + row) * n + top + source_col] : T(0);
    }
    __syncthreads();
    for (int index = lane; index < tile * columns; index += threads) {
        const int row = index / columns;
        const int col = index % columns;
        T value = T(0);
        #pragma unroll
        for (int k = 0; k < tile; ++k) {
            value = multiply_add(b[row][k], a[k][col], value);
        }
        right[row][col] = value;
    }
    __syncthreads();
    for (int index = lane; index < tile * columns; index += threads) {
        const int row = index / columns;
        const int col = index % columns;
        T value = T(0);
        #pragma unroll
        for (int k = 0; k < tile; ++k) {
            value = multiply_add(c[row][k], right[k][col], value);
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

template <typename T, Product kind, bool compact_status = false, int depth_tile = 16,
          int product_tile = 64, int thread_tile = 4, bool vectorized = false, bool inplace = false>
__global__ void cutlass_multiply_tiles(
    const T* factor,
    const T* inverse,
    const T* temporary,
    T* output,
    int n,
    int half,
    int row_stride,
    int col_stride,
    int* info,
    T* diagonal = nullptr) {
    constexpr int threads_per_axis = product_tile / thread_tile;
    constexpr int product_threads = threads_per_axis * threads_per_axis;
    __shared__ T a_tile[depth_tile][product_tile + 1];
    __shared__ T b_tile[depth_tile][product_tile];
    const int lane = threadIdx.x;
    const int local_col = (lane % threads_per_axis) * thread_tile;
    const int local_row = (lane / threads_per_axis) * thread_tile;
    const int top = blockIdx.z * 2 * half;
    const int bottom = top + half;
    // Store each pair's right product in the unused upper triangle. Full
    // pairs use the symmetric block; a partial tail shifts its columns left
    // so the half-wide rectangle remains inside the matrix.
    const int temporary_col = bottom + half <= n ? bottom : n - half;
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
    T sum[thread_tile][thread_tile] = {};
    T partial[thread_tile][thread_tile] = {};
    for (int k_base = first_k; k_base < depth; k_base += depth_tile) {
        if constexpr (vectorized && kind == Product::gram) {
            static_assert(std::is_same_v<T, float> && kind == Product::gram && thread_tile == 4);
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
        } else if constexpr (vectorized && kind == Product::left) {
            static_assert(std::is_same_v<T, float> && kind == Product::left && thread_tile == 4);
            constexpr int vectors_per_depth = depth_tile / 4;
            constexpr int vectors_per_row = product_tile / 4;
            #pragma unroll
            for (int index = lane; index < product_tile * vectors_per_depth; index += product_threads) {
                const int local_a_row = index / vectors_per_depth;
                const int local_a_k = (index % vectors_per_depth) * 4;
                const int row = row_begin + local_a_row;
                const int k = k_base + local_a_k;
                float4 loaded = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (row < rows && k < depth && k <= row) {
                    const float* values = inverse + (bottom + row) * n + bottom + k;
                    if (k + 3 < depth && k + 3 <= row) {
                        loaded = *reinterpret_cast<const float4*>(values);
                    } else {
                        loaded.x = values[0];
                        if (k + 1 < depth && k + 1 <= row) loaded.y = values[1];
                        if (k + 2 < depth && k + 2 <= row) loaded.z = values[2];
                    }
                }
                a_tile[local_a_k][local_a_row] = loaded.x;
                a_tile[local_a_k + 1][local_a_row] = loaded.y;
                a_tile[local_a_k + 2][local_a_row] = loaded.z;
                a_tile[local_a_k + 3][local_a_row] = loaded.w;
            }
            #pragma unroll
            for (int index = lane; index < depth_tile * vectors_per_row; index += product_threads) {
                const int inner = index / vectors_per_row;
                const int column = (index % vectors_per_row) * 4;
                const int k = k_base + inner;
                const int col = col_begin + column;
                const float4 b = (k < depth && col < cols)
                    ? *reinterpret_cast<const float4*>(temporary + (top + k) * n + temporary_col + col)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int swap = depth_tile == 32 ? column / 32 : 0;
                b_tile[inner][column ^ swap] = b.x;
                b_tile[inner][(column + 1) ^ swap] = b.y;
                b_tile[inner][(column + 2) ^ swap] = b.z;
                b_tile[inner][(column + 3) ^ swap] = b.w;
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
                T a = 0;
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
                T b = 0;
                if (col < cols && k_b < depth) {
                    if constexpr (kind == Product::left) {
                        b = temporary[(top + k_b) * n + temporary_col + col];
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
                    partial[i][j] = multiply_add(a_tile[k][local_row + i], b_tile[k][shared_col], partial[i][j]);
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
                    partial[i][j] = 0;
                }
            }
        }
    }
    if constexpr (vectorized && kind == Product::gram) {
        const int row = row_begin + local_row;
        const int col = col_begin + local_col;
        if (row_begin > col_begin && row + 3 < n && col + 3 < n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (!inplace) {
                    *reinterpret_cast<float4*>(output + (row + i) * n + col) =
                        make_float4(sum[i][0], sum[i][1], sum[i][2], sum[i][3]);
                }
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
                    if constexpr (inplace) {
                        if (col <= row) {
                            if (row == col) {
                                diagonal[row] = sum[i][j];
                            } else {
                                output[col * n + row] = sum[i][j];
                            }
                        }
                    } else if (col <= row) {
                        output[row * n + col] = sum[i][j];
                        if (row != col) {
                            output[col * n + row] = sum[i][j];
                        }
                    }
                } else if constexpr (kind == Product::right) {
                    output[(top + row) * n + temporary_col + col] = sum[i][j];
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

// The in-place Gram launch writes its results into the still-free upper
// triangle and keeps the diagonal in a small vector, so it never overwrites
// the lower-triangular inverse it is still reading.  This second launch
// mirrors each 32x32 upper tile into its lower counterpart and fills the
// diagonal, using shared memory so both global reads and writes coalesce.
template <typename T>
__global__ void cutlass_mirror_gram(const T* diagonal, T* output, int n) {
    const int tile_row = static_cast<int>((sqrtf(8.0f * blockIdx.x + 1.0f) - 1.0f) * 0.5f);
    const int col_tile = blockIdx.x - tile_row * (tile_row + 1) / 2;
    const int row0 = tile_row * 32;
    const int col0 = col_tile * 32;
    if (tile_row == col_tile) {
        for (int index = threadIdx.x + threadIdx.y * blockDim.x;
             index < 32 * 32; index += blockDim.x * blockDim.y) {
            const int row = row0 + index / 32;
            const int col = col0 + index % 32;
            if (row < n && col < n) {
                if (row == col) {
                    output[row * n + col] = diagonal[row];
                } else if (row > col) {
                    output[row * n + col] = output[col * n + row];
                }
            }
        }
        return;
    }
    __shared__ T tile[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int upper_row0 = col0;
    const int upper_col0 = row0;
    for (int r = ty; r < 32; r += blockDim.y) {
        const int gr = upper_row0 + r;
        const int gc = upper_col0 + tx;
        tile[r][tx] = (gr < n && gc < n) ? output[gr * n + gc] : T(0);
    }
    __syncthreads();
    for (int c = ty; c < 32; c += blockDim.y) {
        const int gr = row0 + c;
        const int gc = col0 + tx;
        if (gr < n && gc < n) {
            output[gr * n + gc] = tile[tx][c];
        }
    }
}

bool dense_matrix_storage(const at::Tensor& matrix, int64_t& batch_stride) {
    if (matrix.layout() != at::kStrided || matrix.dim() < 2) {
        return false;
    }
    const int64_t n = matrix.size(-1);
    if (n <= 0 || matrix.size(-2) != n) {
        return false;
    }
    const int64_t batch = matrix.numel() / (n * n);
    if (batch <= 0) {
        return false;
    }
    if (matrix.dim() == 2) {
        batch_stride = 0;
        return matrix.is_contiguous() || (matrix.stride(0) == 1 && matrix.stride(1) == n);
    }
    if (matrix.is_contiguous() || matrix.transpose(-1, -2).is_contiguous()) {
        batch_stride = n * n;
        return true;
    }
    if (matrix.dim() == 3) {
        const bool row_major = matrix.stride(2) == 1 && matrix.stride(1) == n;
        const bool column_major = matrix.stride(2) == n && matrix.stride(1) == 1;
        if ((row_major || column_major) && matrix.stride(0) >= n * n) {
            batch_stride = matrix.stride(0);
            return true;
        }
    }
    return false;
}

template <typename T>
using MultiplyTilesFn = void (*)(const T*, const T*, const T*, T*, int, int, int, int, int*, T*);

template <typename T, bool Inplace>
MultiplyTilesFn<T> select_gram(bool compact, bool narrow_tiles, bool deeper_gram, bool float_vector) {
    if (compact) {
        return cutlass_multiply_tiles<T, Product::gram, true, 16, 32, 2, false, Inplace>;
    }
    if (narrow_tiles) {
        return cutlass_multiply_tiles<T, Product::gram, false, 16, 32, 2, false, Inplace>;
    }
    if constexpr (std::is_same_v<T, float>) {
        if (float_vector) {
            return deeper_gram
                ? cutlass_multiply_tiles<T, Product::gram, false, 32, 64, 4, true, Inplace>
                : cutlass_multiply_tiles<T, Product::gram, false, 16, 64, 4, true, Inplace>;
        }
    }
    if (deeper_gram) {
        return cutlass_multiply_tiles<T, Product::gram, false, 32, 64, 4, false, Inplace>;
    }
    return cutlass_multiply_tiles<T, Product::gram, false, 16, 64, 4, false, Inplace>;
}

template <typename T>
std::tuple<at::Tensor, at::Tensor> invert_blocked_factor(
    const at::Tensor& factor, const at::Tensor& product, int n,
    int row_stride, int col_stride, cudaStream_t stream, bool upper) {
    const auto options = factor.options();
    auto* product_data = product.mutable_data_ptr<T>();
    const auto* source = factor.const_data_ptr<T>();
    const bool aliases_factor =
        static_cast<const void*>(product_data) == static_cast<const void*>(source);
    // The output buffer can also hold the evolving inverse when it is not
    // aliasing the factor, or when the factor already occupies the same
    // row-major lower-triangle layout the kernels read and write.  A
    // column-major lower factor is moved into that layout in place first; its
    // upper-triangle source addresses are disjoint from the row-major lower
    // destination addresses.  Small orders keep the separate workspace so the
    // extra Gram mirror pass does not dominate their short critical path.
    constexpr int min_inplace_order = 2048;
    const bool row_major_lower = !upper && row_stride == n && col_stride == 1;
    const bool column_major_lower = !upper && row_stride == 1 && col_stride == n;
    const bool reuse_output = n >= min_inplace_order &&
        (!aliases_factor || row_major_lower || column_major_lower);
    if (aliases_factor && reuse_output && column_major_lower) {
        const dim3 block(32, 32);
        const dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);
        cutlass_transpose_lower_inplace<T><<<grid, block, 0, stream>>>(
            product_data, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        row_stride = n;
        col_stride = 1;
    }

    const int tile_count = (n + diagonal_tile - 1) / diagonal_tile;
    bool compact = n <= 1024;
#ifndef USE_ROCM
    // These intermediate widths did better with separate launches on Ada.
    compact = compact && n != 320 && n != 384;
#endif
    auto info = compact ? at::empty({tile_count + 1}, options.dtype(at::kInt)) :
        at::zeros({}, options.dtype(at::kInt));
    at::Tensor inverse;
    T* inverse_data;
    if (reuse_output) {
        inverse_data = product_data;
    } else {
        inverse = at::empty({n, n}, options);
        inverse_data = inverse.mutable_data_ptr<T>();
    }
    const auto invert = compact ? cutlass_invert_diagonal_tiles<false, true, T> : cutlass_invert_diagonal_tiles<false, false, T>;
    invert<<<tile_count, 128, 0, stream>>>(
        source, inverse_data, info.data_ptr<int>(), n, row_stride, col_stride, 0, 0);
    int first_half = diagonal_tile;
    if (compact) {
        first_half *= 2;
        const bool partial = n % first_half > diagonal_tile;
        const dim3 merge_grid(diagonal_tile / 8, n / first_half + partial);
        const auto merge = partial ? cutlass_merge_diagonal_pair<T, true> : cutlass_merge_diagonal_pair<T, false>;
        merge<<<merge_grid, 128, 0, stream>>>(source, inverse_data, n, row_stride, col_stride);
    }
#ifdef USE_ROCM
    const bool narrow_tiles = n <= (std::is_same_v<T, float> ? 1152 : 2048);
    const bool deeper_merge = (1536 <= n && n <= 3072) || n >= 3584;
    const bool deeper_gram = !narrow_tiles;
#else
    const bool narrow_tiles = n <= (std::is_same_v<T, float> ? 1280 : 2048);
    constexpr bool deeper_merge = false;
    constexpr bool deeper_gram = false;
#endif
    // More independent blocks cover the small and intermediate matrices.
    // The wide path amortizes global reads when there is work for every SM.
    const int tile = narrow_tiles ? 32 : previous_tile;
    constexpr int product_threads = 256;
    auto multiply_right = deeper_merge ? cutlass_multiply_tiles<T, Product::right, false, 32> :
        cutlass_multiply_tiles<T, Product::right>;
    auto multiply_left = deeper_merge ? cutlass_multiply_tiles<T, Product::left, false, 32> :
        cutlass_multiply_tiles<T, Product::left>;
    const bool float_vector = std::is_same_v<T, float> && n % 4 == 0 &&
        reinterpret_cast<uintptr_t>(product_data) % alignof(float4) == 0;
    auto gram = select_gram<T, false>(compact, narrow_tiles, deeper_gram, float_vector);
    auto gram_inplace = select_gram<T, true>(compact, narrow_tiles, deeper_gram, float_vector);
    if (narrow_tiles) {
        multiply_right = cutlass_multiply_tiles<T, Product::right, false, 16, 32, 2>;
        multiply_left = cutlass_multiply_tiles<T, Product::left, false, 16, 32, 2>;
    } else if constexpr (std::is_same_v<T, float>) {
        // The left merge reads the row-major inverse along its reduction
        // axis, so adjacent lanes share a row once the matrix is wide
        // enough to amortize the wider loads. The packed right product is
        // contiguous, so both operands use four-element loads.
        if (n >= 2048 && float_vector) {
            multiply_left = deeper_merge ? cutlass_multiply_tiles<T, Product::left, false, 32, 64, 4, true> :
                cutlass_multiply_tiles<T, Product::left, false, 16, 64, 4, true>;
        }
    }
    if (first_half < n) {
        // [A 0; B C]^-1 = [A^-1, 0; -C^-1 B A^-1, C^-1]. Each level
        // combines disjoint pairs of diagonal blocks with two tiled products.
        // The right product occupies the still-unused symmetric upper block
        // of each pair, so the inverse matrix doubles as its own scratch and
        // the upper triangle is overwritten only by the final Gram launch.
        for (int half = first_half; half < n; half *= 2) {
            const int tiles = (std::min(half, n - half) + tile - 1) / tile;
            const int column_tiles = (half + tile - 1) / tile;
            const int pairs = (n + half - 1) / (2 * half);
            const dim3 grid(column_tiles, tiles, pairs);
            multiply_right<<<grid, product_threads, 0, stream>>>(
                source, inverse_data, nullptr, inverse_data, n, half, row_stride, col_stride, nullptr, nullptr);
            multiply_left<<<grid, product_threads, 0, stream>>>(
                nullptr, inverse_data, inverse_data, inverse_data, n, half, 0, 0, nullptr, nullptr);
        }
    }
    const int tiles = (n + tile - 1) / tile;
    if (reuse_output) {
        auto diagonal = at::empty({n}, options);
        auto* diagonal_data = diagonal.mutable_data_ptr<T>();
        gram_inplace<<<tiles * (tiles + 1) / 2, product_threads, 0, stream>>>(
            nullptr, inverse_data, nullptr, product_data, n, 0, 0, 0, info.data_ptr<int>(), diagonal_data);
        const int tile_count = (n + diagonal_tile - 1) / diagonal_tile;
        const int mirror_blocks = tile_count * (tile_count + 1) / 2;
        cutlass_mirror_gram<T><<<mirror_blocks, dim3(diagonal_tile, 8), 0, stream>>>(
            diagonal.const_data_ptr<T>(), product_data, n);
    } else {
        gram<<<tiles * (tiles + 1) / 2, product_threads, 0, stream>>>(
            nullptr, inverse_data, nullptr, product_data, n, 0, 0, 0, info.data_ptr<int>(), nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {product, compact ? info.select(0, 0) : info};
}

struct PinnedInt {
    int* ptr = nullptr;
    PinnedInt() {
        C10_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), sizeof(int), cudaHostAllocDefault));
    }
    ~PinnedInt() {
        if (ptr != nullptr) cudaFreeHost(ptr);
    }
    PinnedInt(const PinnedInt&) = delete;
    PinnedInt& operator=(const PinnedInt&) = delete;
};

int copy_status(const at::Tensor& status, cudaStream_t stream) {
    static thread_local PinnedInt host;
    C10_CUDA_CHECK(cudaMemcpyAsync(host.ptr, status.const_data_ptr<int>(), sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    return *host.ptr;
}

std::tuple<at::Tensor, int> cholesky_inverse(
    const at::Tensor& factor, bool upper, const std::optional<at::Tensor>& out) {
    TORCH_CHECK(factor.is_cuda() && factor.dim() >= 2 && !factor.is_neg() &&
                    (factor.scalar_type() == at::kFloat || factor.scalar_type() == at::kDouble),
                "cholesky_inverse requires square FP32 or FP64 CUDA or HIP factors");
    const int64_t n64 = factor.size(-1);
    TORCH_CHECK(factor.size(-2) == n64 && n64 > 0 && n64 <= 8192,
                "unsupported cholesky_inverse dimension");
    const int64_t batch64 = factor.numel() / (n64 * n64);
    TORCH_CHECK(batch64 > 0 && batch64 <= (1 << 20), "unsupported cholesky_inverse batch");
    const bool batched = factor.dim() > 2;
    TORCH_CHECK(!batched || n64 <= 64, "batched cholesky_inverse supports orders through 64");
    int64_t input_batch_stride = 0;
    TORCH_CHECK(dense_matrix_storage(factor, input_batch_stride),
                "cholesky_inverse requires dense matrices or padded batches");
    const c10::cuda::CUDAGuard device_guard(factor.device());
    const auto stream = at::cuda::getCurrentCUDAStream(factor.get_device());
    const int n = static_cast<int>(n64);
    const int batch = static_cast<int>(batch64);
    TORCH_CHECK(n <= 4096 || factor.scalar_type() == at::kFloat,
                "FP64 Cholesky inverse supports orders through 4096");
    const int row_stride = factor.stride(upper ? -1 : -2);
    const int col_stride = factor.stride(upper ? -2 : -1);
    int64_t output_batch_stride = 0;
    if (out) {
        TORCH_CHECK(out->device() == factor.device() && out->scalar_type() == factor.scalar_type() &&
                        out->sizes() == factor.sizes() && !out->is_neg() &&
                        dense_matrix_storage(*out, output_batch_stride),
                    "out must match the factor's dtype, size and device");
    }
    const auto options = factor.options();
    at::Tensor product;
    if (!out) {
        const auto sizes = factor.sizes();
        const auto ndim = factor.dim();
        std::vector<int64_t> strides(ndim);
        strides[ndim - 1] = n;
        strides[ndim - 2] = 1;
        if (ndim > 2) {
            strides[ndim - 3] = static_cast<int64_t>(n) * n;
            for (int64_t index = ndim - 4; index >= 0; --index) {
                strides[index] = strides[index + 1] * sizes[index + 1];
            }
        }
        product = at::empty_strided(sizes, strides, options);
        output_batch_stride = batched ? static_cast<int64_t>(n) * n : 0;
    } else {
        product = *out;
    }
    if (n <= 2 * diagonal_tile) {
        auto info = at::empty({}, options.dtype(at::kInt));
        if (batched) {
            C10_CUDA_CHECK(cudaMemsetAsync(info.data_ptr<int>(), 0x7f, sizeof(int), stream));
        }
        AT_DISPATCH_FLOATING_TYPES(factor.scalar_type(), "cholesky_inverse_small", [&] {
            const auto* src = factor.const_data_ptr<scalar_t>();
            auto* dst = product.mutable_data_ptr<scalar_t>();
            auto* status = info.data_ptr<int>();
#ifdef USE_ROCM
            constexpr bool par = true;
            bool diag = n <= 16;
#else
            constexpr bool par = std::is_same_v<scalar_t, float>;
            bool diag = n <= diagonal_tile;
#endif
            int nt = diag ? 128 : (par ? 1024 : 256);
            if (batched) {
#ifdef USE_ROCM
                if (n <= 16) {
                    diag = true;
                    nt = n <= 5 ? 32 : (n <= 8 ? 64 : (n <= 11 ? 128 : 256));
                } else if (n <= 32) {
                    if constexpr (std::is_same_v<scalar_t, float>) {
                        if (batch <= 32) {
                            diag = false;
                            nt = 1024;
                        } else if (batch <= 128) {
                            diag = false;
                            nt = 512;
                        } else {
                            diag = true;
                            nt = 128;
                        }
                    } else {
                        diag = false;
                        nt = batch <= 64 ? 1024 : 512;
                    }
                } else {
                    diag = false;
                    nt = batch <= 64 ? 1024 : 512;
                }
#else
                if (n <= 16) {
                    diag = true;
                    nt = n <= 5 ? 32 : (n <= 8 ? 64 : (n <= 11 ? 128 : 256));
                } else if (n <= 32) {
                    if (batch <= 64) {
                        diag = false;
                        nt = 1024;
                    } else if (batch <= 256) {
                        diag = false;
                        nt = 512;
                    } else if constexpr (std::is_same_v<scalar_t, float>) {
                        diag = true;
                        nt = 128;
                    } else {
                        diag = false;
                        nt = 256;
                    }
                } else {
                    diag = false;
                    nt = batch <= 128 ? 1024 : 512;
                }
#endif
            }
            if (diag) {
                if (batched) {
                    cutlass_invert_diagonal_tiles<true, false, scalar_t, true><<<batch, nt, 0, stream>>>(
                        src, dst, status, n, row_stride, col_stride,
                        input_batch_stride, output_batch_stride);
                } else {
                    cutlass_invert_diagonal_tiles<true, false, scalar_t><<<1, nt, 0, stream>>>(
                        src, dst, status, n, row_stride, col_stride, 0, 0);
                }
            } else if (n <= 32) {
                if (batched) {
                    cutlass_invert_small_factor<scalar_t, 32, par, true><<<batch, nt, 0, stream>>>(
                        src, dst, status, n, row_stride, col_stride,
                        input_batch_stride, output_batch_stride);
                } else {
                    cutlass_invert_small_factor<scalar_t, 32, par><<<1, nt, 0, stream>>>(
                        src, dst, status, n, row_stride, col_stride, 0, 0);
                }
            } else {
                if (batched) {
                    cutlass_invert_small_factor<scalar_t, 64, par, true>
                        <<<batch, nt, 0, stream>>>(
                            src, dst, status, n, row_stride, col_stride,
                            input_batch_stride, output_batch_stride);
                } else {
                    cutlass_invert_small_factor<scalar_t, 64, par>
                        <<<1, nt, 0, stream>>>(
                            src, dst, status, n, row_stride, col_stride, 0, 0);
                }
            }
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {product, copy_status(info, stream)};
    }
    return AT_DISPATCH_FLOATING_TYPES(factor.scalar_type(), "cholesky_inverse_blocked", [&] {
        auto [result, info] = invert_blocked_factor<scalar_t>(
            factor, product, n, row_stride, col_stride, stream, upper);
        return std::make_tuple(result, copy_status(info, stream));
    });
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("cholesky_inverse", &cholesky_inverse);
}
