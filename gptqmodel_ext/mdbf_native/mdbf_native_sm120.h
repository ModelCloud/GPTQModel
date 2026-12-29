// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Native SM120 CUDA entry points for MDBF v1 inference.
//
// The packed sign and envelope buffers are authoritative. Decoded factors are
// scratch owned by one call; none of these entry points caches them.
//
// Contract:
// - Operation: for each MDBF path p, y += (x V_p) U_p^T, where U_p is [N, r]
//   and V_p is [K, r], followed by FP32 bias and one output-dtype cast.
// - Dispatch: exact SM120 only.  FP16 and FP32 inputs use the fused decode-
//   and-GEMV kernels for M <= 8.  BF16 always uses native decode plus FP32
//   GEMM so its output rounding matches the reference reduction.  FP16 uses
//   high/low factor GEMM at M >= 2048 when the caller guarantees FP16 factor
//   range; all other shapes use FP32 decode plus FP32 GEMM.
// - Numerics: decode is FP32 and bit-exact with decode_factor for envelopes
//   up to four; FP32 accumulation and bias precede the single output cast.
// - Scratch: every decoded factor is a per-call allocation released when the
//   call returns.  No dense factor is retained.
// - Runtime: eager only, no graph-capture claim, no host synchronization.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

enum MdbfNativeDType : int {
  MDBF_NATIVE_F16 = 0,
  MDBF_NATIVE_BF16 = 1,
  MDBF_NATIVE_F32 = 2,
};

// Decode one factor into a temporary [rows, rank] FP32 matrix.
cudaError_t mdbf_native_decode_f32(
    const uint8_t* signs, const __half* row_envelopes,
    const __half* rank_envelopes, float* out, int64_t rows, int64_t rank,
    int64_t envelopes, cudaStream_t stream);

// Decode one factor into FP16 high/low residual planes [2, rows, rank].
cudaError_t mdbf_native_decode_pair(
    const uint8_t* signs, const __half* row_envelopes,
    const __half* rank_envelopes, __half* out, int64_t rows, int64_t rank,
    int64_t envelopes, cudaStream_t stream);

// Split a FP32 matrix into FP16 high/low planes [2, total].
cudaError_t mdbf_native_split_pair(const float* in, __half* out, int64_t total,
                                   cudaStream_t stream);

// Compute the largest absolute FP32 value into `out[0]`.
cudaError_t mdbf_native_absmax(const float* in, float* out, int64_t total,
                               cudaStream_t stream);

// Scale a FP32 matrix into the safe FP16 range, then split it into FP16
// high/low planes. `scale_out[0]` stores the applied scale and
// `scale_out[1]` its reciprocal.
cudaError_t mdbf_native_split_or_accumulate(
    const float* projection, const float* max_abs, const uint8_t* signs,
    const __half* row_env, const __half* rank_env, float* output,
    __half* pair, int64_t rows, int64_t columns, int64_t rank,
    int64_t envelopes, bool first, cudaStream_t stream);

// Fused small-M projection for one path. x is FP32 [m, k], p_scratch is
// [m, rank], and acc is [m, n] already zero-initialized. The function adds
// this path's contribution to acc.
cudaError_t mdbf_native_fused_path(
    const float* x, const uint8_t* u_signs, const __half* u_row,
    const __half* u_rank, const uint8_t* v_signs, const __half* v_row,
    const __half* v_rank, float* p_scratch, float* acc, int64_t m, int64_t n,
    int64_t k, int64_t rank, int64_t envelopes, cudaStream_t stream);

cudaError_t mdbf_native_fill_zero(float* ptr, int64_t total,
                                  cudaStream_t stream);

// Add optional FP32 bias to acc and cast to out_dtype.
cudaError_t mdbf_epilogue(const float* acc, const float* bias, void* out,
                          int64_t m, int64_t n, int out_dtype,
                                                cudaStream_t stream);
