// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/DeviceType.h>
#include <c10/core/DispatchKey.h>
#include <c10/core/impl/LocalDispatchKeySet.h>

#include "cuda/q_matrix.cuh"
#include "cuda/q_gemm.cuh"

namespace gptqmodel_exllamav2 {

// Bound each transient reconstruction tile.  The dense fallback runs only for
// activations above MAX_Q_GEMM_ROWS or for non-FP16 inputs, but it used to
// materialize the entire K x N weight matrix (up to 172 MiB for an FP32
// 4096 x 11008 layer).  Keep the weight tile, input cast and FP32 matmul
// staging tensor independent and bounded; every allocation is released before
// the forward returns.
constexpr int64_t kDenseHalfWeightScratchBytes = 16LL * 1024 * 1024;
constexpr int64_t kDenseFloatWeightScratchBytes = 64LL * 1024 * 1024;
constexpr int64_t kDenseInputScratchBytes = 32LL * 1024 * 1024;
constexpr int64_t kDenseResultScratchBytes = 16LL * 1024 * 1024;

inline int dense_tile_columns(int height, int width, int element_bytes, int64_t budget)
{
    int64_t columns = budget /
        (int64_t(std::max(height, 1)) * int64_t(element_bytes));
    columns = (columns / 128) * 128;
    if (columns < 4) columns = 4;
    if (columns > width) columns = width;
    // The GPTQ reconstruct kernel loads four packed columns at a time.  Widths
    // are multiples of 32, so a width below 128 is already 4-column aligned.
    return static_cast<int>(columns);
}

inline int dense_row_tile(int rows, int height, int tile_columns)
{
    const int64_t input_rows = kDenseInputScratchBytes /
        (int64_t(std::max(height, 1)) * 4);
    const int64_t result_rows = kDenseResultScratchBytes /
        (int64_t(std::max(tile_columns, 1)) * 4);
    int64_t row_cap = std::min(input_rows, result_rows);
    if (row_cap < 1) row_cap = 1;
    if (row_cap > rows) row_cap = rows;
    return static_cast<int>(row_cap);
}

inline void dense_half_fallback(
    QMatrix* qm,
    const half* a,
    half* c,
    float* c_float,
    int size_m,
    int size_n,
    int size_k,
    cublasHandle_t handle,
    const at::Device& device)
{
    const bool wide_output = c_float != nullptr;
    const int tile_columns = dense_tile_columns(
        size_k, size_n, sizeof(half), kDenseHalfWeightScratchBytes);
    const auto options = at::TensorOptions().dtype(at::kHalf).device(device);
    for (int col = 0; col < size_n; col += tile_columns) {
        const int tile = std::min(tile_columns, size_n - col);
        at::Tensor weights = at::empty({size_k, tile}, options);
        half* weight_ptr = reinterpret_cast<half*>(weights.data_ptr());
        qm->reconstruct(weight_ptr, col, tile, tile);
        if (wide_output) {
            gemm_half_half_float_cuda(
                handle, a, weight_ptr, c_float + col,
                size_m, tile, size_k, true, tile, size_n);
        } else {
            gemm_half_half_cuda(
                handle, a, weight_ptr, c + col,
                size_m, tile, size_k, true, tile, size_n);
        }
    }
    if (qm->is_gptq) {
        qm->repair_gptq_prefill(
            a, wide_output ? nullptr : c, wide_output ? c_float : nullptr, size_m);
    }
}

inline void dense_float_fallback(
    QMatrix* qm,
    const at::Tensor& a,
    at::Tensor& c)
{
    const int size_m = static_cast<int>(a.size(0));
    const int size_k = static_cast<int>(a.size(1));
    const int size_n = static_cast<int>(c.size(1));
    const int tile_columns = dense_tile_columns(
        size_k, size_n, 4, kDenseFloatWeightScratchBytes);
    const int row_tile = dense_row_tile(size_m, size_k, tile_columns);
    const auto float_options = a.options().dtype(at::kFloat);
    const auto half_options = a.options().dtype(at::kHalf);
    const bool single_row_tile = size_m <= row_tile;
    at::Tensor cached_activation;
    if (single_row_tile) {
        if (qm->is_gptq) {
            const c10::impl::ExcludeDispatchKeyGuard no_autocast(
                c10::DispatchKey::AutocastCUDA);
            cached_activation = a.to(at::kFloat);
        } else {
            cached_activation = a.to(at::kFloat);
        }
    }

    for (int col = 0; col < size_n; col += tile_columns) {
        const int tile = std::min(tile_columns, size_n - col);
        at::Tensor weights_float;
        at::Tensor weights_half;
        if (qm->is_gptq) {
            weights_float = at::empty({size_k, tile}, float_options);
            qm->reconstruct_gptq(
                reinterpret_cast<float*>(weights_float.data_ptr()), col, tile, tile);
        } else {
            weights_half = at::empty({size_k, tile}, half_options);
            qm->reconstruct(
                reinterpret_cast<half*>(weights_half.data_ptr()), col, tile, tile);
            weights_float = weights_half.to(at::kFloat);
        }

        for (int row = 0; row < size_m; row += row_tile) {
            const int rows = std::min(row_tile, size_m - row);
            at::Tensor result;
            if (qm->is_gptq) {
                const c10::impl::ExcludeDispatchKeyGuard no_autocast(
                    c10::DispatchKey::AutocastCUDA);
                at::Tensor activation = single_row_tile
                    ? cached_activation
                    : a.narrow(0, row, rows).to(at::kFloat);
                result = at::mm(activation, weights_float);
            } else {
                at::Tensor activation = single_row_tile
                    ? cached_activation
                    : a.narrow(0, row, rows).to(at::kFloat);
                result = at::mm(activation, weights_float);
            }
            c.narrow(0, row, rows).narrow(1, col, tile).copy_(result);
        }
    }
}

}  // namespace gptqmodel_exllamav2
