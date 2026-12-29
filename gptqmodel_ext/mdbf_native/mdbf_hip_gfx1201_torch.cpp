// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Torch bindings for the native gfx1201 HIP MDBF decode kernels.
//
// Decode and epilogue are handcrafted HIP.  Dense multiplies use ATen's
// rocBLAS dispatch (with FP32 output for FP16 high/low terms) so BF16/FP32
// output rounding matches the Torch oracle and avoids the slow legacy
// hipblasGemmEx kernel selected on R9700.

#include <torch/extension.h>
#include <torch/library.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <optional>

#include "mdbf_hip_gfx1201.h"

namespace {

void check_hip(hipError_t status, const char* what) {
    TORCH_CHECK(status == hipSuccess, what, ": ", hipGetErrorString(status));
}

int dtype_code(at::ScalarType type) {
    switch (type) {
        case at::kFloat:
            return MDBF_NATIVE_DTYPE_F32;
        case at::kHalf:
            return MDBF_NATIVE_DTYPE_F16;
        case at::kBFloat16:
            return MDBF_NATIVE_DTYPE_BF16;
        default:
            TORCH_CHECK(false, "mdbf_native_hip: unsupported activation dtype ", type);
    }
}

void check_factor(const torch::Tensor& signs, const torch::Tensor& row_env,
                  const torch::Tensor& rank_env, int64_t paths, int64_t rows,
                  int64_t rank, int64_t envelopes, const char* name) {
    TORCH_CHECK(signs.dim() == 2, "mdbf_native_hip: ", name, "_signs must be 2-D");
    TORCH_CHECK(row_env.dim() == 3, "mdbf_native_hip: ", name, "_row must be 3-D");
    TORCH_CHECK(rank_env.dim() == 3, "mdbf_native_hip: ", name, "_rank must be 3-D");
    TORCH_CHECK(signs.scalar_type() == at::kByte, "mdbf_native_hip: ", name, "_signs must be uint8");
    TORCH_CHECK(row_env.scalar_type() == at::kHalf && rank_env.scalar_type() == at::kHalf,
                "mdbf_native_hip: ", name, " envelopes must be float16");
    TORCH_CHECK(signs.is_cuda() && row_env.is_cuda() && rank_env.is_cuda(),
                "mdbf_native_hip: ", name, " buffers must be on a GPU");
    TORCH_CHECK(signs.device() == row_env.device() && row_env.device() == rank_env.device(),
                "mdbf_native_hip", name, " buffers must share a device");
    TORCH_CHECK(signs.size(0) == paths && row_env.size(0) == paths && rank_env.size(0) == paths,
                "mdbf_native_hip", name, " path count mismatch");
    TORCH_CHECK(row_env.size(1) == rows && rank_env.size(1) == rank,
                "mdbf_native_hip", name, " factor shape mismatch");
    TORCH_CHECK(row_env.size(2) == envelopes && rank_env.size(2) == envelopes,
                "mdbf_native_hip", name, " envelope count mismatch");
    const int64_t expected_signs = (rows * rank + 7) / 8;
    TORCH_CHECK(signs.size(1) == expected_signs,
                "mdbf_native_hip", name, " sign bytes mismatch");
}

torch::Tensor linear_dispatch(
    torch::Tensor x,
    torch::Tensor u_signs,
    torch::Tensor u_row,
    torch::Tensor u_rank,
    torch::Tensor v_signs,
    torch::Tensor v_row,
    torch::Tensor v_rank,
    std::optional<torch::Tensor> bias,
    bool use_fp16) {
    TORCH_CHECK(x.dim() == 2, "mdbf_native_hip_linear: activation must be 2-D");
    TORCH_CHECK(x.is_cuda(), "mdbf_native_hip_linear: activation must be on a GPU");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                    x.scalar_type() == at::kBFloat16,
                "mdbf_native_hips_linear: unsupported activation dtype");
    TORCH_CHECK(u_signs.dim() == 2 && u_row.dim() == 3 && u_rank.dim() == 3 &&
                    v_signs.dim() == 2 && v_row.dim() == 3 && v_rank.dim() == 3,
                "mdbf_native_hip_linear: MDBF factor tensors have invalid ranks");

    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t paths = u_signs.size(0);
    const int64_t n = u_row.size(1);
    const int64_t rank = u_rank.size(1);
    const int64_t envelopes = u_row.size(2);
    TORCH_CHECK(paths > 0 && n > 0 && k > 0 && rank > 0 && envelopes > 0,
                "mdbf_native_h_linear: invalid MDBF shape");
    TORCH_CHECK(v_row.size(1) == k, "mdbf_native_hips_linear: V rows must match K");

    check_factor(u_signs, u_row, u_rank, paths, n, rank, envelopes, "u");
    check_factor(v_signs, v_row, v_rank, paths, k, rank, envelopes, "v");
    TORCH_CHECK(u_signs.device() == x.device() && v_signs.device() == x.device() &&
                    u_row.device() == x.device() && u_rank.device() == x.device() &&
                    v_row.device() == x.device() && v_rank.device() == x.device(),
                "mdbf_native_hips_linear: all tensors must share the activation device");

    auto xc = x.contiguous();
    auto u_signs_c = u_signs.contiguous();
    auto u_row_c = u_row.contiguous();
    auto u_rank_c = u_rank.contiguous();
    auto v_signs_c = v_signs.contiguous();
    auto v_row_c = v_row.contiguous();
    auto v_rank_c = v_rank.contiguous();

    torch::Tensor bias_c;
    const float* bias_ptr = nullptr;
    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda() && bias->device() == x.device(),
                    "mdbf_native_h_linear: bias must share the activation device");
        TORCH_CHECK(bias->numel() == n, "mdbf_native_h_linear: bias length must equal N");
        bias_c = bias->to(at::kFloat).contiguous();
        bias_ptr = bias_c.data_ptr<float>();
    }

    auto out = torch::empty({m, n}, x.options());
    if (m == 0) {
        return out;
    }

    const c10::cuda::CUDAGuard guard(x.device());
    const hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const auto float_options = x.options().dtype(at::kFloat);
    const auto half_options = x.options().dtype(at::kHalf);
    const int64_t u_sign_bytes = (n * rank + 7) / 8;
    const int64_t v_sign_bytes = (k * rank + 7) / 8;
    const int64_t u_row_stride = n * envelopes;
    const int64_t u_rank_stride = rank * envelopes;
    const int64_t v_row_stride = k * envelopes;
    const int64_t v_rank_stride = rank * envelopes;

    auto u_row_ptr = u_row_c.data_ptr<at::Half>();
    auto u_rank_ptr = u_rank_c.data_ptr<at::Half>();
    auto v_row_ptr = v_row_c.data_ptr<at::Half>();
    auto v_rank_ptr = v_rank_c.data_ptr<at::Half>();
    auto u_sign_ptr = u_signs_c.data_ptr<uint8_t>();
    auto v_sign_ptr = v_signs_c.data_ptr<uint8_t>();

    const bool fp16_path = use_fp16 && x.scalar_type() == at::kHalf;
    torch::Tensor out_f32;
    torch::Tensor last_scale;

    if (fp16_path) {
        auto max_abs = torch::empty({1}, float_options);
        for (int64_t p = 0; p < paths; ++p) {
            auto v_hi = torch::empty({k, rank}, half_options);
            auto v_lo = torch::empty({k, rank}, half_options);
            check_hip(
                mdbf_hip_decode_f16_pair(
                    v_sign_ptr + p * v_sign_bytes,
                    v_row_ptr + p * v_row_stride,
                    v_rank_ptr + p * v_rank_stride,
                    k, rank, envelopes,
                    v_hi.data_ptr(), v_lo.data_ptr(), stream),
                "mdbf_hip_decode_f16_pair(v)");

            auto z = at::mm(xc, v_hi, at::kFloat);
            z.add_(at::mm(xc, v_lo, at::kFloat));
            auto z_hi = torch::empty({m, rank}, half_options);
            auto z_lo = torch::empty({m, rank}, half_options);
            auto scale = torch::empty({2}, float_options);
            check_hip(
                mdbf_hip_absmax(
                    z.data_ptr<float>(), max_abs.data_ptr<float>(),
                    m * rank, stream),
                "mdbf_hip_absmax");
            check_hip(
                mdbf_hip_split_f32_to_f16_scaled(
                    z.data_ptr<float>(), max_abs.data_ptr<float>(),
                    m * rank, z_hi.data_ptr(), z_lo.data_ptr(),
                    scale.data_ptr<float>(), stream),
                "mdbf_hip_split_f32_to_f16_scaled");
            z.reset();

            auto u_hi = torch::empty({n, rank}, half_options);
            auto u_lo = torch::empty({n, rank}, half_options);
            check_hip(
                mdbf_hip_decode_f16_pair(
                    u_sign_ptr + p * u_sign_bytes,
                    u_row_ptr + p * u_row_stride,
                    u_rank_ptr + p * u_rank_stride,
                    n, rank, envelopes,
                    u_hi.data_ptr(), u_lo.data_ptr(), stream),
                "mdbf_hip_decode_f16_pair(u)");

            if (!out_f32.defined()) {
                out_f32 = at::mm(z_hi, u_hi.t(), at::kFloat);
            } else {
                out_f32.mul_(scale[0] / last_scale[0]);
                at::addmm_out(
                    out_f32, out_f32, z_hi, u_hi.t(), at::kFloat, 1.0, 1.0);
            }
            at::addmm_out(out_f32, out_f32, z_lo, u_hi.t(), at::kFloat, 1.0, 1.0);
            at::addmm_out(out_f32, out_f32, z_hi, u_lo.t(), at::kFloat, 1.0, 1.0);
            last_scale = scale;
        }
    } else {
        auto x_f32 = x.scalar_type() == at::kFloat ? xc : xc.to(at::kFloat);
        out_f32 = torch::zeros({m, n}, float_options);
        for (int64_t p = 0; p < paths; ++p) {
            auto v_f32 = torch::empty({k, rank}, float_options);
            check_hip(
                mdbf_hip_decode_f32(
                    v_sign_ptr + p * v_sign_bytes,
                    v_row_ptr + p * v_row_stride,
                    v_rank_ptr + p * v_rank_stride,
                    k, rank, envelopes, v_f32.data_ptr<float>(), stream),
                "mdbf_hip_decode_f32(v)");

            auto z = at::mm(x_f32, v_f32);
            auto u_f32 = torch::empty({n, rank}, float_options);
            check_hip(
                mdbf_hip_decode_f32(
                    u_sign_ptr + p * u_sign_bytes,
                    u_row_ptr + p * u_row_stride,
                    u_rank_ptr + p * u_rank_stride,
                    n, rank, envelopes, u_f32.data_ptr<float>(), stream),
                "mdbf_hip_decode_f32(u)");

            out_f32 = at::addmm(out_f32, z, u_f32.t());
        }
    }

    check_hip(
        mdbf_hip_epilogue(
            out_f32.data_ptr<float>(),
            bias_ptr,
            m, n,
            dtype_code(x.scalar_type()),
            out.data_ptr(),
            fp16_path ? last_scale.data_ptr<float>() + 1 : nullptr,
            stream),
        "mdbf_hip_epilogue");
    return out;
}

}  // namespace

TORCH_LIBRARY(mdbf_native_hip, m) {
    m.def(
        "linear(Tensor x, Tensor u_signs, Tensor u_row, Tensor u_rank, "
        "Tensor v_signs, Tensor v_row, Tensor v_rank, Tensor? bias=None, "
        "bool use_fp16=False) -> Tensor");
}

TORCH_LIBRARY_IMPL(mdbf_native_hip, CUDA, m) {
    m.impl("linear", &linear_dispatch);
}
