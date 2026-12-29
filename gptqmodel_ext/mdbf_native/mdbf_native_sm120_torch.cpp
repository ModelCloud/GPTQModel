// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Torch bindings for the native SM120 MDBF kernels.

#include <torch/extension.h>
#include <torch/library.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <optional>

#include "mdbf_native_sm120.h"

namespace {

void check_ok(cudaError_t status, const char* what) {
  TORCH_CHECK(status == cudaSuccess, what, " failed: ", cudaGetErrorString(status));
}

int dtype_code(const torch::Tensor& tensor) {
  switch (tensor.scalar_type()) {
    case at::kHalf:
      return MDBF_NATIVE_F16;
    case at::kBFloat16:
      return MDBF_NATIVE_BF16;
    case at::kFloat:
      return MDBF_NATIVE_F32;
    default:
      TORCH_CHECK(false, "unsupported MDBF activation dtype: ", tensor.scalar_type());
  }
}

void check_like(const torch::Tensor& tensor, const torch::Tensor& reference,
                const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.device() == reference.device(), name,
              " must be on the same device as x");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_signs(const torch::Tensor& signs, const torch::Tensor& reference,
                 int64_t paths, int64_t rows, int64_t rank, const char* name) {
  check_like(signs, reference, name);
  TORCH_CHECK(signs.dim() == 2, name, " must be 2-D");
  TORCH_CHECK(signs.scalar_type() == at::kByte, name, " must be uint8");
  TORCH_CHECK(signs.size(0) == paths, name, " path count mismatch");
  const int64_t expected = (rows * rank + 7) / 8;
  TORCH_CHECK(signs.size(1) == expected, name, " expected ", expected,
              " bytes for ", rows, "x", rank, ", got ", signs.size(1));
}

void check_envelopes(const torch::Tensor& env, const torch::Tensor& reference,
                     int64_t paths, int64_t rows, int64_t envelopes,
                     const char* name) {
  check_like(env, reference, name);
  TORCH_CHECK(env.dim() == 3, name, " must be 3-D");
  TORCH_CHECK(env.scalar_type() == at::kHalf, name, " must be float16");
  TORCH_CHECK(env.size(0) == paths, name, " path count mismatch");
  TORCH_CHECK(env.size(1) == rows, name, " row count mismatch");
  TORCH_CHECK(env.size(2) == envelopes, name, " envelope count mismatch");
}

const uint8_t* sign_base(const torch::Tensor& tensor, int64_t path, int64_t bytes) {
  return tensor.data_ptr<uint8_t>() + path * bytes;
}

const __half* env_base(const torch::Tensor& tensor, int64_t path, int64_t rows,
                       int64_t envelopes) {
  return reinterpret_cast<const __half*>(tensor.data_ptr()) +
         path * rows * envelopes;
}

int64_t mdbf_linear_out(torch::Tensor x, torch::Tensor u_signs_in,
                        torch::Tensor u_row_in, torch::Tensor u_rank_in,
                        torch::Tensor v_signs_in, torch::Tensor v_row_in,
                        torch::Tensor v_rank_in,
                        std::optional<torch::Tensor> bias_in, torch::Tensor out,
                        int64_t mode, bool use_fp16_factors) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  const torch::Tensor xc = x.contiguous();
  TORCH_CHECK(xc.dim() == 2, "x must be 2-D");
  const int64_t m = xc.size(0);
  const int64_t k = xc.size(1);
  const int out_dtype = dtype_code(xc);

  const torch::Tensor u_signs = u_signs_in.contiguous();
  const torch::Tensor u_row = u_row_in.contiguous();
  const torch::Tensor u_rank = u_rank_in.contiguous();
  const torch::Tensor v_signs = v_signs_in.contiguous();
  const torch::Tensor v_row = v_row_in.contiguous();
  const torch::Tensor v_rank = v_rank_in.contiguous();

  TORCH_CHECK(u_row.dim() == 3 && v_row.dim() == 3 && u_rank.dim() == 3 &&
                  v_rank.dim() == 3,
              "MDBF envelope tensors must be 3-D [paths, rows, envelopes]");
  const int64_t paths = u_row.size(0);
  const int64_t n = u_row.size(1);
  const int64_t envelopes = u_row.size(2);
  const int64_t rank = u_rank.size(1);
  TORCH_CHECK(paths > 0 && n >= 0 && envelopes > 0 && rank >= 0,
              "MDBF paths, rows, envelopes and rank must be valid");
  TORCH_CHECK(v_row.size(1) == k, "v_row rows must match x features");
  TORCH_CHECK(v_row.size(0) == paths, "v_row path count mismatch");
  TORCH_CHECK(v_row.size(2) == envelopes, "v_row envelope count mismatch");
  TORCH_CHECK(u_rank.size(0) == paths && u_rank.size(2) == envelopes,
              "u_rank shape mismatch");
  TORCH_CHECK(v_rank.size(0) == paths && v_rank.size(1) == rank &&
                  v_rank.size(2) == envelopes,
              "v_rank shape mismatch");

  check_signs(u_signs, xc, paths, n, rank, "u_signs");
  check_signs(v_signs, xc, paths, k, rank, "v_signs");
  check_envelopes(u_row, xc, paths, n, envelopes, "u_row");
  check_envelopes(u_rank, xc, paths, rank, envelopes, "u_rank");
  check_envelopes(v_row, xc, paths, k, envelopes, "v_row");
  check_envelopes(v_rank, xc, paths, rank, envelopes, "v_rank");

  check_like(out, xc, "out");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == m && out.size(1) == n,
              "out must be [", m, ", ", n, "]");
  TORCH_CHECK(out.scalar_type() == xc.scalar_type(),
              "out dtype must match x");

  std::optional<torch::Tensor> bias_f32;
  if (bias_in.has_value()) {
    const torch::Tensor bias = bias_in->contiguous();
    check_like(bias, xc, "bias");
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == n,
                "bias must be [", n, "]");
    bias_f32 = bias.to(at::kFloat).contiguous();
  }

  TORCH_CHECK(mode >= 0 && mode <= 3, "mode must be 0 (auto), 1 (fused), "
                                       "2 (fp16 high/low), or 3 (fp32 gemm)");
  int path = (int)mode;
  if (path == 0) {
    if (m <= 8 && xc.scalar_type() != at::kBFloat16) {
      path = 1;
    } else if (xc.scalar_type() == at::kHalf && use_fp16_factors &&
               m >= 2048) {
      path = 2;
    } else {
      path = 3;
    }
  }
  if (path == 1) {
    TORCH_CHECK(m <= 8, "fused MDBF GEMV requires at most 8 rows");
    TORCH_CHECK(xc.scalar_type() != at::kBFloat16,
                "fused MDBF GEMV is not selected for bfloat16 output because "
                "its reduction order can cross a bfloat16 rounding boundary; "
                "use the decode plus FP32 GEMM path");
  }
  if (path == 2) {
    TORCH_CHECK(xc.scalar_type() == at::kHalf,
                "FP16 high/low MDBF path requires float16 input");
  }

  if (m == 0 || n == 0) return 0;

  const auto stream = at::cuda::getCurrentCUDAStream(xc.device().index()).stream();
  const c10::cuda::CUDAGuard device_guard(xc.device());
  const auto f32_opts = xc.options().dtype(at::kFloat);
  const auto f16_opts = xc.options().dtype(at::kHalf);

  // An FP32 output is already the exact accumulator layout, so accumulate into
  // it directly instead of holding a second [m, n] FP32 buffer. The epilogue
  // reads and writes each element in the same thread, so in-place is safe.
  torch::Tensor acc =
      out.scalar_type() == at::kFloat ? out : torch::empty({m, n}, f32_opts);
  torch::Tensor last_scale;

  if (k > 0 && rank > 0) {
    if (path == 1) {
      check_ok(mdbf_native_fill_zero(acc.data_ptr<float>(), m * n, stream),
               "mdbf_native_fill_zero");
      const torch::Tensor x_f32 = xc.scalar_type() == at::kFloat
                                      ? xc
                                      : xc.to(at::kFloat).contiguous();
      auto p32 = torch::empty({m, rank}, f32_opts);
      for (int64_t p = 0; p < paths; ++p) {
        check_ok(
            mdbf_native_fused_path(
                x_f32.data_ptr<float>(),
                sign_base(u_signs, p, u_signs.size(1)),
                env_base(u_row, p, n, envelopes),
                env_base(u_rank, p, rank, envelopes),
                sign_base(v_signs, p, v_signs.size(1)),
                env_base(v_row, p, k, envelopes),
                env_base(v_rank, p, rank, envelopes),
                p32.data_ptr<float>(), acc.data_ptr<float>(), m, n, k, rank,
                envelopes, stream),
            "mdbf_native_fused_path");
      }
    } else if (path == 2) {
      bool first = true;
      auto max_abs = torch::empty({1}, f32_opts);
      for (int64_t p = 0; p < paths; ++p) {
        auto v_pair = torch::empty({2, k, rank}, f16_opts);
        check_ok(
            mdbf_native_decode_pair(
                sign_base(v_signs, p, v_signs.size(1)),
                env_base(v_row, p, k, envelopes),
                env_base(v_rank, p, rank, envelopes),
                reinterpret_cast<__half*>(v_pair.data_ptr()), k, rank,
                envelopes, stream),
            "mdbf_native_decode_pair(v)");

        auto p32 = torch::empty({m, rank}, f32_opts);
        at::mm_out(p32, xc, v_pair[0], at::kFloat);
        at::addmm_out(p32, p32, xc, v_pair[1], at::kFloat, 1, 1);
        v_pair.reset();

        auto scale = torch::empty({2}, f32_opts);
        auto p_pair = torch::empty({2, m, rank}, f16_opts);
        check_ok(
            mdbf_native_absmax(p32.data_ptr<float>(),
                               max_abs.data_ptr<float>(), m * rank, stream),
            "mdbf_native_absmax");
        check_ok(
            mdbf_native_split_pair_scaled(
                p32.data_ptr<float>(), max_abs.data_ptr<float>(),
                reinterpret_cast<__half*>(p_pair.data_ptr()),
                scale.data_ptr<float>(), m * rank, stream),
            "mdbf_native_split_pair_scaled");
        p32.reset();

        auto u_pair = torch::empty({2, n, rank}, f16_opts);
        check_ok(
            mdbf_native_decode_pair(
                sign_base(u_signs, p, u_signs.size(1)),
                env_base(u_row, p, n, envelopes),
                env_base(u_rank, p, rank, envelopes),
                reinterpret_cast<__half*>(u_pair.data_ptr()), n, rank,
                envelopes, stream),
            "mdbf_native_decode_pair(u)");
        if (first) {
          at::mm_out(acc, p_pair[0], u_pair[0].t(), at::kFloat);
          first = false;
        } else {
          acc.mul_(scale[0] / last_scale[0]);
          at::addmm_out(acc, acc, p_pair[0], u_pair[0].t(), at::kFloat, 1, 1);
        }
        at::addmm_out(acc, acc, p_pair[1], u_pair[0].t(), at::kFloat, 1, 1);
        at::addmm_out(acc, acc, p_pair[0], u_pair[1].t(), at::kFloat, 1, 1);
        last_scale = scale;
        p_pair.reset();
        u_pair.reset();
      }
    } else {
      bool first = true;
      const torch::Tensor x_f32 = xc.scalar_type() == at::kFloat
                                      ? xc
                                      : xc.to(at::kFloat).contiguous();
      for (int64_t p = 0; p < paths; ++p) {
        auto v32 = torch::empty({k, rank}, f32_opts);
        check_ok(
            mdbf_native_decode_f32(
                sign_base(v_signs, p, v_signs.size(1)),
                env_base(v_row, p, k, envelopes),
                env_base(v_rank, p, rank, envelopes),
                v32.data_ptr<float>(), k, rank, envelopes, stream),
            "mdbf_native_decode_f32(v)");
        auto p32 = torch::empty({m, rank}, f32_opts);
        at::mm_out(p32, x_f32, v32);
        v32.reset();
        auto u32 = torch::empty({n, rank}, f32_opts);
        check_ok(
            mdbf_native_decode_f32(
                sign_base(u_signs, p, u_signs.size(1)),
                env_base(u_row, p, n, envelopes),
                env_base(u_rank, p, rank, envelopes),
                u32.data_ptr<float>(), n, rank, envelopes, stream),
            "mdbf_native_decode_f32(u)");
        if (first) {
          at::mm_out(acc, p32, u32.t());
          first = false;
        } else {
          at::addmm_out(acc, acc, p32, u32.t());
        }
        p32.reset();
        u32.reset();
      }
    }
  } else {
    check_ok(mdbf_native_fill_zero(acc.data_ptr<float>(), m * n, stream),
             "mdbf_native_fill_zero");
  }
  check_ok(cudaGetLastError(), "mdbf native kernel launch");

  const float* bias_ptr =
      bias_f32.has_value() ? bias_f32->data_ptr<float>() : nullptr;
  const float* inv_scale =
      path == 2 ? last_scale.data_ptr<float>() + 1 : nullptr;
  check_ok(mdbf_epilogue(acc.data_ptr<float>(), bias_ptr, out.data_ptr(), m, n,
                         out_dtype, inv_scale, stream),
           "mdbf_epilogue");
  return path;
}

void mdbf_decode_out(torch::Tensor signs_in, torch::Tensor row_in,
                     torch::Tensor rank_in, torch::Tensor out) {
  TORCH_CHECK(signs_in.is_cuda(), "signs must be a CUDA tensor");
  const torch::Tensor signs = signs_in.contiguous();
  const torch::Tensor row = row_in.contiguous();
  const torch::Tensor rank = rank_in.contiguous();
  check_like(signs, signs, "signs");
  check_like(row, signs, "row_envelopes");
  check_like(rank, signs, "rank_envelopes");
  check_like(out, signs, "out");

  TORCH_CHECK(signs.dim() == 1 && signs.scalar_type() == at::kByte,
              "signs must be a 1-D uint8 tensor");
  TORCH_CHECK(row.dim() == 2 && row.scalar_type() == at::kHalf,
              "row_envelopes must be a 2-D float16 tensor");
  TORCH_CHECK(rank.dim() == 2 && rank.scalar_type() == at::kHalf,
              "rank_envelopes must be a 2-D float16 tensor");
  const int64_t rows = row.size(0);
  const int64_t envelopes = row.size(1);
  const int64_t rank_dim = rank.size(0);
  TORCH_CHECK(rank.size(1) == envelopes, "envelope counts must match");
  TORCH_CHECK(envelopes > 0, "envelopes must be positive");
  TORCH_CHECK(signs.size(0) == (rows * rank_dim + 7) / 8,
              "sign buffer size mismatch");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == rows && out.size(1) == rank_dim,
              "out must be [rows, rank]");
  TORCH_CHECK(out.scalar_type() == at::kFloat, "out must be float32");
  if (rows == 0 || rank_dim == 0) return;

  const auto stream = at::cuda::getCurrentCUDAStream(signs.device().index()).stream();
  const c10::cuda::CUDAGuard guard(signs.device());
  check_ok(mdbf_native_decode_f32(
               signs.data_ptr<uint8_t>(),
               reinterpret_cast<const __half*>(row.data_ptr()),
               reinterpret_cast<const __half*>(rank.data_ptr()),
               out.data_ptr<float>(), rows, rank_dim, envelopes, stream),
           "mdbf_native_decode_f32");
  check_ok(cudaGetLastError(), "mdbf_native_decode_f32 launch");
}

void mdbf_decode_pair_out(torch::Tensor signs_in, torch::Tensor row_in,
                          torch::Tensor rank_in, torch::Tensor out) {
  TORCH_CHECK(signs_in.is_cuda(), "signs must be a CUDA tensor");
  const torch::Tensor signs = signs_in.contiguous();
  const torch::Tensor row = row_in.contiguous();
  const torch::Tensor rank = rank_in.contiguous();
  check_like(signs, signs, "signs");
  check_like(row, signs, "row_envelopes");
  check_like(rank, signs, "rank_envelopes");
  check_like(out, signs, "out");

  TORCH_CHECK(signs.dim() == 1 && signs.scalar_type() == at::kByte,
              "signs must be a 1-D uint8 tensor");
  TORCH_CHECK(row.dim() == 2 && row.scalar_type() == at::kHalf,
              "row_envelopes must be a 2-D float16 tensor");
  TORCH_CHECK(rank.dim() == 2 && rank.scalar_type() == at::kHalf,
              "rank_envelopes must be a 2-D float16 tensor");
  const int64_t rows = row.size(0);
  const int64_t envelopes = row.size(1);
  const int64_t rank_dim = rank.size(0);
  TORCH_CHECK(rank.size(1) == envelopes, "envelope counts must match");
  TORCH_CHECK(envelopes > 0, "envelopes must be positive");
  TORCH_CHECK(signs.size(0) == (rows * rank_dim + 7) / 8,
              "sign buffer size mismatch");
  TORCH_CHECK(out.dim() == 3 && out.size(0) == 2 && out.size(1) == rows &&
                  out.size(2) == rank_dim,
              "out must be [2, rows, rank]");
  TORCH_CHECK(out.scalar_type() == at::kHalf,
              "out must be float16");
  if (rows == 0 || rank_dim == 0) return;

  const auto stream = at::cuda::getCurrentCUDAStream(signs.device().index()).stream();
  const c10::cuda::CUDAGuard guard(signs.device());
  check_ok(mdbf_native_decode_pair(
               signs.data_ptr<uint8_t>(),
               reinterpret_cast<const __half*>(row.data_ptr()),
               reinterpret_cast<const __half*>(rank.data_ptr()),
               reinterpret_cast<__half*>(out.data_ptr()), rows, rank_dim,
               envelopes, stream),
           "mdbf_native_decode_pair");
  check_ok(cudaGetLastError(), "mdbf_native_decode_pair launch");
}

}  // namespace

TORCH_LIBRARY(gptqmodel_mdbf_sm120, m) {
  m.def("mdbf_linear(Tensor x, Tensor u_signs, Tensor u_row, Tensor u_rank, "
        "Tensor v_signs, Tensor v_row, Tensor v_rank, Tensor? bias, "
        "Tensor(a!) out, int mode, bool use_fp16_factors) -> int");
  m.def("mdbf_decode(Tensor signs, Tensor row_envelopes, "
        "Tensor rank_envelopes, Tensor(a!) out) -> ()");
  m.def("mdbf_decode_pair(Tensor signs, Tensor row_envelopes, "
        "Tensor rank_envelopes, Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(gptqmodel_mdbf_sm120, CUDA, m) {
  m.impl("mdbf_linear", &mdbf_linear_out);
  m.impl("mdbf_decode", &mdbf_decode_out);
  m.impl("mdbf_decode_pair", &mdbf_decode_pair_out);
}
