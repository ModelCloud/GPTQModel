// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <type_traits>

struct GptqDecodeView {
    const uint32_t* words;
    const uint32_t* zeros;
    const half* scales;
    const uint16_t* perm;
    int height;
    int width;
    int groupsize;
    int q_weight_stride;
    int qzeros_stride;
    int scales_stride;

    __device__ float weight(int row, int column) const
    {
        const int lane = row % 8;
#if QMODE_4BIT == 1
        // ExLlama places the even nibbles before the odd nibbles.
        const int shift = 4 * (lane / 2) + 16 * (lane % 2);
#else
        const int shift = 4 * lane;
#endif
        const int group = row / groupsize;
        const int code = (words[int64_t(row / 8) * q_weight_stride + column] >> shift) & 15;
        const int zero = (zeros[int64_t(group) * qzeros_stride + column / 8] >> (4 * (column % 8))) & 15;
        return (code - zero) * __half2float(scales[int64_t(group) * scales_stride + column]);
    }

    __device__ int input_index(int row) const
    {
        return perm == nullptr ? row : perm[row];
    }
};

static GptqDecodeView gptq_decode_view(const QMatrix& matrix)
{
    return {matrix.cuda_q_weight, matrix.cuda_gptq_qzeros, matrix.cuda_gptq_scales,
            matrix.cuda_q_perm, matrix.height, matrix.width, matrix.groupsize,
            matrix.q_weight_stride, matrix.qzeros_stride, matrix.scales_stride};
}

static __global__ void cutlass_reconstruct_gptq_float(
    GptqDecodeView view, float* output, int col_start, int tile_width, int out_width)
{
    const int64_t elements = int64_t(view.height) * tile_width;
    for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < elements; index += int64_t(gridDim.x) * blockDim.x)
    {
        const int column = index % tile_width;
        const int row = index / tile_width;
        output[int64_t(view.input_index(row)) * out_width + column] =
            view.weight(row, col_start + column);
    }
}

template <typename T>
static __global__ void cutlass_repair_gptq_half_prefill(
    GptqDecodeView view, const half* input, T* output, int64_t elements)
{
    for (int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < elements; index += int64_t(gridDim.x) * blockDim.x)
    {
        float current;
        if constexpr (std::is_same_v<T, half>)
            current = __half2float(output[index]);
        else
            current = output[index];
        if (isfinite(current)) continue;
        const int column = index % view.width;
        const half* input_row = input + (index / view.width) * view.height;
        double acc = 0.0;
        bool wide = false;
        for (int row = 0; row < view.height; ++row)
        {
            const float weight = view.weight(row, column);
            wide |= fabsf(weight) > 65504.0f;
            acc += double(__half2float(input_row[view.input_index(row)])) * weight;
        }
        if (wide) {
            if constexpr (std::is_same_v<T, half>)
                output[index] = __double2half(acc);
            else
                output[index] = float(acc);
        }
    }
}

void QMatrix::reconstruct_gptq(float* out, int col_start, int tile_width, int out_width) const
{
    constexpr int threads = 256;
    const int tile = tile_width > 0 ? tile_width : width;
    const int out_width_eff = out_width > 0 ? out_width : width;
    const int64_t elements = int64_t(height) * tile;
    if (elements == 0) return;
    const int blocks = std::min<int64_t>((elements + threads - 1) / threads, 4096);
    cutlass_reconstruct_gptq_float<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        gptq_decode_view(*this), out, col_start, tile, out_width_eff);
}

void QMatrix::repair_gptq_prefill(const half* input, half* out, float* wide_out, int rows) const
{
    constexpr int threads = 128;
    const int64_t elements = int64_t(rows) * width;
    if (elements == 0) return;
    const int blocks = std::min<int64_t>((elements + threads - 1) / threads, 4096);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (wide_out != nullptr)
        cutlass_repair_gptq_half_prefill<<<blocks, threads, 0, stream>>>(gptq_decode_view(*this), input, wide_out, elements);
    else
        cutlass_repair_gptq_half_prefill<<<blocks, threads, 0, stream>>>(gptq_decode_view(*this), input, out, elements);
}
