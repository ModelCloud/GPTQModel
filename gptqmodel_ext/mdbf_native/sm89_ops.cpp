// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Torch bindings and dispatch for the SM89 MDBF v1 inference kernels.
//
// The packed mdbf_v1 buffers are authoritative. Small batches use the native
// fused decode+GEMV kernels; large batches decode into per-call scratch and
// use cuBLAS for the dense GEMMs. No decoded factor survives the call.

#include <torch/extension.h>
#include <torch/library.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "sm89.h"

namespace {

constexpr int64_t kSmallMThresholdFp16 = 8;
constexpr int64_t kSmallMThresholdWide = 8;

void ok(cudaError_t status, const char* what) {
  TORCH_CHECK(status == cudaSuccess, what, " failed: ", cudaGetErrorString(status));
}

int dtype_code(at::ScalarType dtype) {
  switch (dtype) {
    case at::kFloat:
      return MDBF_SM89_DTYPE_F32;
    case at::kHalf:
      return MDBF_SM89_DTYPE_F16;
    case at::kBFloat16:
      return MDBF_SM89_DTYPE_BF16;
    default:
      TORCH_CHECK(false, "MDBF SM89 does not support dtype ", dtype);
  }
}

void check_cuda_like(const at::Tensor& t, const at::Tensor& ref, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.device() == ref.device(), name, " must be on the same device as x");
}

int64_t ceil_div(int64_t value, int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

at::Tensor decode(
    at::Tensor signs,
    at::Tensor row_envelopes,
    at::Tensor rank_envelopes) {
  TORCH_CHECK(signs.is_cuda(), "signs must be a CUDA tensor");
  TORCH_CHECK(row_envelopes.is_cuda(), "row_envelopes must be a CUDA tensor");
  TORCH_CHECK(rank_envelopes.is_cuda(), "rank_envelopes must be a CUDA tensor");
  TORCH_CHECK(row_envelopes.device() == signs.device(), "row_envelopes device mismatch");
  TORCH_CHECK(rank_envelopes.device() == signs.device(), "rank_envelopes device mismatch");
  TORCH_CHECK(signs.dim() == 1, "signs must be 1D");
  TORCH_CHECK(row_envelopes.dim() == 2, "row_envelopes must be 2D");
  TORCH_CHECK(rank_envelopes.dim() == 2, "rank_envelopes must be 2D");
  TORCH_CHECK(signs.scalar_type() == at::kByte, "signs must be uint8");
  TORCH_CHECK(row_envelopes.scalar_type() == at::kHalf, "row_envelopes must be float16");
  TORCH_CHECK(rank_envelopes.scalar_type() == at::kHalf, "rank_envelopes must be float16");
  TORCH_CHECK(row_envelopes.size(1) == rank_envelopes.size(1),
              "row and rank envelope counts must match");

  const at::Tensor signs_c = signs.contiguous();
  const at::Tensor row_c = row_envelopes.contiguous();
  const at::Tensor rank_c = rank_envelopes.contiguous();
  const int64_t rows = row_c.size(0);
  const int64_t rank = rank_c.size(0);
  const int64_t envelopes = row_c.size(1);
  TORCH_CHECK(rows > 0 && rank > 0 && envelopes > 0,
              "MDBF factor dimensions must be positive");
  TORCH_CHECK(signs_c.size(0) == ceil_div(rows * rank, 8),
              "signs byte count does not match rows x rank");

  at::Tensor out = at::empty({rows, rank}, signs_c.options().dtype(at::kFloat));
  const c10::cuda::CUDAGuard guard(signs_c.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  ok(mdbf_sm89_decode_fp32(
         signs_c.data_ptr<uint8_t>(),
         reinterpret_cast<const __half*>(row_c.data_ptr<at::Half>()),
         reinterpret_cast<const __half*>(rank_c.data_ptr<at::Half>()),
         rows, rank, static_cast<int>(envelopes),
         out.data_ptr<float>(), stream),
     "mdbf_sm89_decode_fp32");
  return out;
}

at::Tensor decode_pair(
    at::Tensor signs,
    at::Tensor row_envelopes,
    at::Tensor rank_envelopes) {
  TORCH_CHECK(signs.is_cuda(), "signs must be a CUDA tensor");
  TORCH_CHECK(row_envelopes.is_cuda(), "row_envelopes must be a CUDA tensor");
  TORCH_CHECK(rank_envelopes.is_cuda(), "rank_envelopes must be a CUDA tensor");
  TORCH_CHECK(row_envelopes.device() == signs.device(), "row_envelopes device mismatch");
  TORCH_CHECK(rank_envelopes.device() == signs.device(), "rank_envelopes device mismatch");
  TORCH_CHECK(signs.dim() == 1, "signs must be 1D");
  TORCH_CHECK(row_envelopes.dim() == 2 && rank_envelopes.dim() == 2,
              "envelopes must be 2D");
  TORCH_CHECK(signs.scalar_type() == at::kByte, "signs must be uint8");
  TORCH_CHECK(row_envelopes.scalar_type() == at::kHalf,
              "row_envelopes must be float16");
  TORCH_CHECK(rank_envelopes.scalar_type() == at::kHalf,
              "rank_envelopes must be float16");
  TORCH_CHECK(row_envelopes.size(1) == rank_envelopes.size(1),
              "row and rank envelope counts must match");

  const at::Tensor signs_c = signs.contiguous();
  const at::Tensor row_c = row_envelopes.contiguous();
  const at::Tensor rank_c = rank_envelopes.contiguous();
  const int64_t rows = row_c.size(0);
  const int64_t rank = rank_c.size(0);
  const int64_t envelopes = row_c.size(1);
  TORCH_CHECK(rows > 0 && rank > 0 && envelopes > 0,
              "MDBF factor dimensions must be positive");
  TORCH_CHECK(signs_c.size(0) == ceil_div(rows * rank, 8),
              "signs byte count does not match rows x rank");

  at::Tensor out = at::empty({2, rows, rank}, signs_c.options().dtype(at::kHalf));
  __half* hi = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  __half* lo = hi + rows * rank;
  const c10::cuda::CUDAGuard guard(signs_c.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  ok(mdbf_sm89_decode_pair(
         signs_c.data_ptr<uint8_t>(),
         reinterpret_cast<const __half*>(row_c.data_ptr<at::Half>()),
         reinterpret_cast<const __half*>(rank_c.data_ptr<at::Half>()),
         rows, rank, static_cast<int>(envelopes), hi, lo, stream),
     "mdbf_sm89_decode_pair");
  return out;
}

at::Tensor split_pair(at::Tensor src) {
  TORCH_CHECK(src.is_cuda(), "src must be a CUDA tensor");
  const at::Tensor src_c = src.contiguous();
  TORCH_CHECK(src_c.scalar_type() == at::kFloat, "src must be float32");
  const int64_t total = src_c.numel();
  std::vector<int64_t> out_sizes;
  out_sizes.reserve(static_cast<size_t>(src_c.dim()) + 1);
  out_sizes.push_back(2);
  for (const int64_t size : src_c.sizes()) out_sizes.push_back(size);
  at::Tensor out = at::empty(out_sizes, src_c.options().dtype(at::kHalf));
  __half* hi = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  __half* lo = hi + total;
  const c10::cuda::CUDAGuard guard(src_c.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  ok(mdbf_sm89_split_pair(src_c.data_ptr<float>(), hi, lo, total, stream),
     "mdbf_sm89_split_pair");
  return out;
}


void run_large_fp16(
    const at::Tensor& x2,
    const uint8_t* u_signs,
    const __half* u_row,
    const __half* u_rank,
    const uint8_t* v_signs,
    const __half* v_row,
    const __half* v_rank,
    const float* bias,
    at::Tensor& out,
    int64_t m,
    int64_t k,
    int64_t n,
    int64_t rank,
    int64_t paths,
    int64_t envelopes,
    int64_t u_sign_stride,
    int64_t v_sign_stride,
    cudaStream_t stream) {
  const auto half_opts = x2.options().dtype(at::kHalf);
  const auto float_opts = x2.options().dtype(at::kFloat);
  at::Tensor out_acc;
  at::Tensor last_scale;
  at::Tensor max_abs = at::empty({1}, float_opts);

  for (int64_t path = 0; path < paths; ++path) {
    at::Tensor v_pair = at::empty({2, k, rank}, half_opts);
    __half* v_base = reinterpret_cast<__half*>(v_pair.data_ptr<at::Half>());
    __half* v_hi = v_base;
    __half* v_lo = v_base + k * rank;
    ok(mdbf_sm89_decode_pair(
           v_signs + path * v_sign_stride,
           v_row + path * k * envelopes,
           v_rank + path * rank * envelopes,
           k, rank, static_cast<int>(envelopes), v_hi, v_lo, stream),
       "mdbf_sm89_decode_pair");
    at::Tensor v_hi_t = v_pair[0];
    at::Tensor v_lo_t = v_pair[1];
    at::Tensor proj = at::mm(x2, v_hi_t, at::kFloat);
    proj.add_(at::mm(x2, v_lo_t, at::kFloat));
    v_hi_t.reset();
    v_lo_t.reset();
    v_pair.reset();

    at::Tensor z_pair = at::empty({2, m, rank}, half_opts);
    __half* z_hi_ptr = reinterpret_cast<__half*>(z_pair.data_ptr<at::Half>());
    __half* z_lo_ptr = z_hi_ptr + m * rank;
    at::Tensor scale = at::empty({2}, float_opts);
    ok(mdbf_sm89_absmax(
           proj.data_ptr<float>(), max_abs.data_ptr<float>(), m * rank, stream),
       "mdbf_sm89_absmax");
    ok(mdbf_sm89_split_pair_scaled(
           proj.data_ptr<float>(), max_abs.data_ptr<float>(),
           z_hi_ptr, z_lo_ptr, scale.data_ptr<float>(), m * rank, stream),
       "mdbf_sm89_split_pair_scaled");
    proj.reset();

    at::Tensor u_pair = at::empty({2, n, rank}, half_opts);
    __half* u_base = reinterpret_cast<__half*>(u_pair.data_ptr<at::Half>());
    __half* u_hi = u_base;
    __half* u_lo = u_base + n * rank;
    ok(mdbf_sm89_decode_pair(
           u_signs + path * u_sign_stride,
           u_row + path * n * envelopes,
           u_rank + path * rank * envelopes,
           n, rank, static_cast<int>(envelopes), u_hi, u_lo, stream),
       "mdbf_sm89_decode_pair");
    at::Tensor z_hi = z_pair[0];
    at::Tensor z_lo = z_pair[1];
    at::Tensor u_hi_t = u_pair[0].t();
    at::Tensor u_lo_t = u_pair[1].t();
    if (path == 0) {
      out_acc = at::empty({m, n}, float_opts);
      at::mm_out(out_acc, z_hi, u_hi_t, at::kFloat);
    } else {
      out_acc.mul_(scale[0] / last_scale[0]);
      at::addmm_out(out_acc, out_acc, z_hi, u_hi_t, at::kFloat, 1.0, 1.0);
    }
    at::addmm_out(out_acc, out_acc, z_lo, u_hi_t, at::kFloat, 1.0, 1.0);
    at::addmm_out(out_acc, out_acc, z_hi, u_lo_t, at::kFloat, 1.0, 1.0);
    last_scale = scale;
  }

  ok(mdbf_sm89_epilogue(
         out_acc.data_ptr<float>(), bias, out.data_ptr(),
         MDBF_SM89_DTYPE_F16, m, n,
         last_scale.data_ptr<float>() + 1, stream),
     "mdbf_sm89_epilogue");
}

at::Tensor run_large_fp32(
    const at::Tensor& x2,
    const uint8_t* u_signs,
    const __half* u_row,
    const __half* u_rank,
    const uint8_t* v_signs,
    const __half* v_row,
    const __half* v_rank,
    int64_t m,
    int64_t k,
    int64_t n,
    int64_t rank,
    int64_t paths,
    int64_t envelopes,
    int64_t u_sign_stride,
    int64_t v_sign_stride,
    cudaStream_t stream) {
  const auto float_opts = x2.options().dtype(at::kFloat);
  at::Tensor x_f32 = x2.scalar_type() == at::kFloat ? x2 : x2.to(at::kFloat);
  x_f32 = x_f32.contiguous();
  at::Tensor out_acc;

  for (int64_t path = 0; path < paths; ++path) {
    at::Tensor v_f32 = at::empty({k, rank}, float_opts);
    ok(mdbf_sm89_decode_fp32(
           v_signs + path * v_sign_stride,
           v_row + path * k * envelopes,
           v_rank + path * rank * envelopes,
           k, rank, static_cast<int>(envelopes),
           v_f32.data_ptr<float>(), stream),
       "mdbf_sm89_decode_fp32");
    at::Tensor proj = at::mm(x_f32, v_f32);
    v_f32.reset();

    at::Tensor u_f32 = at::empty({n, rank}, float_opts);
    ok(mdbf_sm89_decode_fp32(
           u_signs + path * u_sign_stride,
           u_row + path * n * envelopes,
           u_rank + path * rank * envelopes,
           n, rank, static_cast<int>(envelopes),
           u_f32.data_ptr<float>(), stream),
       "mdbf_sm89_decode_fp32");
    if (path == 0) {
      out_acc = at::empty({m, n}, float_opts);
      at::mm_out(out_acc, proj, u_f32.t());
    } else {
      at::addmm_out(out_acc, out_acc, proj, u_f32.t(), 1.0, 1.0);
    }
    proj.reset();
    u_f32.reset();
  }
  return out_acc;
}

at::Tensor mdbf_forward(
    at::Tensor x,
    at::Tensor u_signs,
    at::Tensor u_row,
    at::Tensor u_rank,
    at::Tensor v_signs,
    at::Tensor v_row,
    at::Tensor v_rank,
    std::optional<at::Tensor> bias,
    bool use_fp16_fast) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "x must have at least one dimension");
  const at::ScalarType x_dtype = x.scalar_type();
  TORCH_CHECK(x_dtype == at::kFloat || x_dtype == at::kHalf || x_dtype == at::kBFloat16,
              "MDBF SM89 supports float16, bfloat16 and float32 activations");
  const int64_t k = x.size(-1);
  TORCH_CHECK(k > 0, "x must have a positive feature dimension");
  const int64_t m = x.numel() / k;

  check_cuda_like(u_signs, x, "u_signs");
  check_cuda_like(u_row, x, "u_row");
  check_cuda_like(u_rank, x, "u_rank");
  check_cuda_like(v_signs, x, "v_signs");
  check_cuda_like(v_row, x, "v_row");
  check_cuda_like(v_rank, x, "v_rank");

  TORCH_CHECK(u_signs.dim() == 2 && u_signs.scalar_type() == at::kByte,
              "u_signs must be uint8 [paths, bytes]");
  TORCH_CHECK(v_signs.dim() == 2 && v_signs.scalar_type() == at::kByte,
              "v_signs must be uint8 [paths, bytes]");
  TORCH_CHECK(u_row.dim() == 3 && u_row.scalar_type() == at::kHalf,
              "u_row must be float16 [paths, N, envelopes]");
  TORCH_CHECK(u_rank.dim() == 3 && u_rank.scalar_type() == at::kHalf,
              "u_rank must be float16 [paths, rank, envelopes]");
  TORCH_CHECK(v_row.dim() == 3 && v_row.scalar_type() == at::kHalf,
              "v_row must be float16 [paths, K, envelopes]");
  TORCH_CHECK(v_rank.dim() == 3 && v_rank.scalar_type() == at::kHalf,
              "v_rank must be float16 [paths, rank, envelopes]");

  const int64_t paths = u_signs.size(0);
  const int64_t out_features = u_row.size(1);
  const int64_t envelopes = u_row.size(2);
  const int64_t rank = u_rank.size(1);
  TORCH_CHECK(paths > 0 && out_features > 0 && envelopes > 0 && rank > 0,
              "MDBF paths, features, envelopes and rank must be positive");
  TORCH_CHECK(u_row.size(0) == paths && u_rank.size(0) == paths &&
              u_rank.size(2) == envelopes,
              "u buffers must share [paths, envelopes]");
  TORCH_CHECK(v_signs.size(0) == paths && v_row.size(0) == paths &&
              v_rank.size(0) == paths && v_row.size(2) == envelopes &&
              v_rank.size(2) == envelopes,
              "v buffers must share [paths, envelopes]");
  TORCH_CHECK(v_row.size(1) == k, "v_row feature dimension must match x");
  TORCH_CHECK(v_rank.size(1) == rank, "v_rank rank dimension must match u_rank");
  TORCH_CHECK(u_signs.size(1) == ceil_div(out_features * rank, 8),
              "u_signs byte count does not match out_features x rank");
  TORCH_CHECK(v_signs.size(1) == ceil_div(k * rank, 8),
              "v_signs byte count does not match in_features x rank");

  const at::Tensor x_c = x.contiguous();
  const at::Tensor u_signs_c = u_signs.contiguous();
  const at::Tensor u_row_c = u_row.contiguous();
  const at::Tensor u_rank_c = u_rank.contiguous();
  const at::Tensor v_signs_c = v_signs.contiguous();
  const at::Tensor v_row_c = v_row.contiguous();
  const at::Tensor v_rank_c = v_rank.contiguous();
  const at::Tensor x2 = x_c.view({m, k});

  std::optional<at::Tensor> bias_c;
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    check_cuda_like(*bias, x, "bias");
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == out_features &&
                bias->scalar_type() == at::kFloat,
                "bias must be float32 [out_features]");
    bias_c = bias->contiguous();
    bias_ptr = bias_c->data_ptr<float>();
  }

  std::vector<int64_t> out_sizes(x_c.sizes().begin(), x_c.sizes().end());
  out_sizes.back() = out_features;
  if (m == 0) return at::empty(out_sizes, x_c.options());

  const c10::cuda::CUDAGuard guard(x_c.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const auto float_opts = x_c.options().dtype(at::kFloat);
  const int out_dtype = dtype_code(x_dtype);

  const uint8_t* u_signs_ptr = u_signs_c.data_ptr<uint8_t>();
  const uint8_t* v_signs_ptr = v_signs_c.data_ptr<uint8_t>();
  const __half* u_row_ptr = reinterpret_cast<const __half*>(
      u_row_c.data_ptr<at::Half>());
  const __half* u_rank_ptr = reinterpret_cast<const __half*>(
      u_rank_c.data_ptr<at::Half>());
  const __half* v_row_ptr = reinterpret_cast<const __half*>(
      v_row_c.data_ptr<at::Half>());
  const __half* v_rank_ptr = reinterpret_cast<const __half*>(
      v_rank_c.data_ptr<at::Half>());
  const int64_t u_sign_stride = u_signs_c.size(1);
  const int64_t v_sign_stride = v_signs_c.size(1);

  // BF16 outputs have only seven significand bits, so a fused accumulation
  // that differs in the last FP32 bits can round to the neighboring BF16
  // value. Keep the cuBLAS-backed path for BF16 and use the fused GEMV only
  // for FP16 and FP32 activations.
  const int64_t small_limit =
      x_dtype == at::kHalf ? kSmallMThresholdFp16
      : x_dtype == at::kFloat ? kSmallMThresholdWide
      : 0;
  if (m <= small_limit) {
    at::Tensor out = at::empty(out_sizes, x_c.options());
    const int64_t tiles = ceil_div(rank, 128);
    const int64_t wanted_splits = ceil_div(128, tiles);
    const int64_t capped_splits = std::min<int64_t>(
        8, std::min<int64_t>(k, wanted_splits));
    const int split_k = static_cast<int>(std::max<int64_t>(1, capped_splits));
    at::Tensor partial = at::empty({split_k, m, rank}, float_opts);
    at::Tensor z = split_k == 1 ? partial : at::empty({m, rank}, float_opts);
    at::Tensor out_acc = at::empty({m, out_features}, float_opts);

    for (int64_t path = 0; path < paths; ++path) {
      ok(mdbf_sm89_gemv_xv(
             x2.data_ptr(), out_dtype,
             v_signs_ptr + path * v_sign_stride,
             v_row_ptr + path * k * envelopes,
             v_rank_ptr + path * rank * envelopes,
             m, k, rank, static_cast<int>(envelopes),
             partial.data_ptr<float>(), split_k, stream),
         "mdbf_sm89_gemv_xv");
      if (split_k > 1) {
        ok(mdbf_sm89_reduce_partials(
               partial.data_ptr<float>(), z.data_ptr<float>(),
               m, rank, split_k, stream),
           "mdbf_sm89_reduce_partials");
      }
      ok(mdbf_sm89_gemv_zu(
             z.data_ptr<float>(),
             u_signs_ptr + path * u_sign_stride,
             u_row_ptr + path * out_features * envelopes,
             u_rank_ptr + path * rank * envelopes,
             m, out_features, rank, static_cast<int>(envelopes),
             out_acc.data_ptr<float>(), path > 0, stream),
         "mdbf_sm89_gemv_zu");
    }
    ok(mdbf_sm89_epilogue(
           out_acc.data_ptr<float>(), bias_ptr, out.data_ptr(),
           out_dtype, m, out_features, nullptr, stream),
       "mdbf_sm89_epilogue");
    return out;
  }

  if (x_dtype == at::kHalf && use_fp16_fast) {
    at::Tensor out = at::empty(out_sizes, x_c.options());
    run_large_fp16(
        x2, u_signs_ptr, u_row_ptr, u_rank_ptr,
        v_signs_ptr, v_row_ptr, v_rank_ptr, bias_ptr, out,
        m, k, out_features, rank, paths, envelopes,
        u_sign_stride, v_sign_stride, stream);
    return out;
  }

  at::Tensor acc = run_large_fp32(
      x2, u_signs_ptr, u_row_ptr, u_rank_ptr,
      v_signs_ptr, v_row_ptr, v_rank_ptr,
      m, k, out_features, rank, paths, envelopes,
      u_sign_stride, v_sign_stride, stream);
  if (x_dtype == at::kFloat) {
    if (bias_c.has_value()) acc.add_(*bias_c);
    return acc.view(out_sizes);
  }
  at::Tensor out = at::empty(out_sizes, x_c.options());
  ok(mdbf_sm89_epilogue(
         acc.data_ptr<float>(), bias_ptr, out.data_ptr(),
         out_dtype, m, out_features, nullptr, stream),
     "mdbf_sm89_epilogue");
  return out;
}

}  // namespace

TORCH_LIBRARY(gptqmodel_mdbf_sm89, m) {
  m.def(
      "forward(Tensor x, Tensor u_signs, Tensor u_row, Tensor u_rank, "
      "Tensor v_signs, Tensor v_row, Tensor v_rank, Tensor? bias, "
      "bool use_fp16_fast) -> Tensor");
  m.def(
      "decode(Tensor signs, Tensor row_envelopes, Tensor rank_envelopes) "
      "-> Tensor");
  m.def(
      "decode_pair(Tensor signs, Tensor row_envelopes, Tensor rank_envelopes) "
      "-> Tensor");
  m.def("split_pair(Tensor src) -> Tensor");
}

TORCH_LIBRARY_IMPL(gptqmodel_mdbf_sm89, CUDA, m) {
  m.impl("forward", &mdbf_forward);
  m.impl("decode", &decode);
  m.impl("decode_pair", &decode_pair);
  m.impl("split_pair", &split_pair);
}
