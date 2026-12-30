// Based on the Hugging Face kernels-community `quantization-gptq` CPU kernel:
// https://github.com/huggingface/kernels-community/tree/c467920211e144ea621d9e8193ff71ec160ce256/quantization-gptq
// Original author: jiqing-feng <jiqing.feng@intel.com> (Intel).
// Modified for GPT-QModel by ModelCloud.ai.

#include "int4_qzero_group_scaled.hpp"

#include <algorithm>

namespace int4_qzero_group_scaled_cpu
{

    // Main dispatcher that selects the best implementation based on runtime CPU features
    void gemm_int4(const torch::Tensor &input, const torch::Tensor &weight, const torch::Tensor &zeros,
        const torch::Tensor &absmax, const std::optional<torch::Tensor> &bias,
        torch::Tensor &out, int64_t blocksize)
    {
        int64_t M = input.size(0);
        int64_t N = weight.size(0);
        int64_t K = input.size(1);
        // strides
        int64_t x_strideM = input.stride(0);
        int64_t out_strideM = out.stride(0);
        const float *bias_ptr = bias.has_value() ? bias->data_ptr<float>() : nullptr;
        const auto *activations = input.data_ptr<at::BFloat16>();
        // VDPBF16PS flushes BF16 subnormal operands even when the group
        // scale would make their contribution visible in the final result.
        const auto is_subnormal = [](at::BFloat16 value) {
            const auto magnitude = value.x & 0x7FFFu;
            return magnitude != 0 && magnitude < 0x80u;
        };
        if (CPUFeatures::hasAVX512BF16() &&
            std::none_of(activations, activations + input.numel(), is_subnormal))
        {
            // Use AVX512 optimized implementation
            int4_qzero_group_scaled_cpu::avx512::gemm_int4_inference<at::BFloat16>(
                M, N, K,
                input.data_ptr<at::BFloat16>(),
                weight.data_ptr<unsigned char>(),
                zeros.data_ptr<uint8_t>(),
                absmax.data_ptr<float>(),
                bias_ptr,
                out.data_ptr<at::BFloat16>(),
                blocksize, x_strideM, out_strideM);
            // An unscaled BF16 dot can overflow before the per-group
            // multiplication brings it back into range. The final BF16
            // exponent detects this regardless of cancellation or NaN payload.
            const auto *data = out.data_ptr<at::BFloat16>();
            if (std::none_of(data, data + out.numel(), [](at::BFloat16 value) {
                    return (value.x & 0x7F80u) == 0x7F80u;
                }))
            {
                return;
            }
        }

        // The rare recovery applies scales before the product and keeps
        // FP64 range through the dot and bias. This preserves small terms
        // that uniformly downscaling the BF16 activation would discard.
        // Bound the transient FP64 planes: decode one 128-column weight tile
        // and multiply it against reusable input row tiles capped at 64 MiB,
        // instead of materialising the full M x K activation and expanded
        // zero/scale planes. Splitting only M keeps the K reduction and column
        // tiles identical to the previous arithmetic.
        const int64_t packing_block_n = 32;
        const int64_t tile_columns = 128;
        const int64_t input_tile_bytes = 64 * 1024 * 1024;
        const int64_t decoded_columns = std::min(tile_columns, N);
        const int64_t K_half = weight.size(1);
        const int64_t input_rows = std::max<int64_t>(
            1,
            input_tile_bytes /
                std::max<int64_t>(1, K * static_cast<int64_t>(sizeof(double))));
        const auto options = input.options().dtype(torch::kDouble);
        const int64_t tile_rows = std::min<int64_t>(input_rows, M);
        // One reusable activation-row buffer and one reusable decoded-weight
        // tile bound the call's scratch instead of allocating per chunk/tile.
        auto wide_input = torch::empty({tile_rows, K}, options);
        auto decoded = torch::empty({decoded_columns, K}, options);
        auto decoded_groups = decoded.view({decoded_columns, zeros.size(0), blocksize});
        for (int64_t row_start = 0; row_start < M; row_start += input_rows)
        {
            const int64_t rows = std::min(input_rows, M - row_start);
            auto wide_chunk = wide_input.narrow(0, 0, rows);
            wide_chunk.copy_(input.narrow(0, row_start, rows));
            for (int64_t start = 0; start < N; start += tile_columns)
            {
                const int64_t columns = std::min(tile_columns, N - start);
                torch::Tensor codes;
                {
                    auto qw = weight.narrow(0, start, columns).reshape({-1, packing_block_n});
                    auto low = torch::bitwise_and(qw, 0x0F);
                    auto high = torch::bitwise_and(torch::bitwise_right_shift(qw, 4), 0x0F);
                    auto restored = torch::cat({low, high}, 1);
                    restored = restored.reshape({columns / packing_block_n, K_half, packing_block_n, 2});
                    restored = restored.transpose(-3, -2);
                    codes = restored.reshape({columns, K_half * 2});
                }
                decoded.narrow(0, 0, columns).copy_(codes);
                // Broadcast each group's zero point and scale over its block
                // instead of materialising expanded [columns, K] planes.
                auto zeros_cols = zeros.narrow(1, start, columns).t().to(torch::kDouble);
                auto scales_cols = absmax.narrow(1, start, columns).t().to(torch::kDouble);
                auto tile_groups = decoded_groups.narrow(0, 0, columns);
                tile_groups.sub_(zeros_cols.unsqueeze(-1));
                tile_groups.mul_(scales_cols.unsqueeze(-1));
                auto result = torch::matmul(wide_chunk, decoded.narrow(0, 0, columns).t());
                if (bias.has_value())
                {
                    result.add_(bias->narrow(0, start, columns));
                }
                out.narrow(0, row_start, rows).narrow(1, start, columns).copy_(result);
            }
        }
    }
} // namespace int4_qzero_group_scaled_cpu
