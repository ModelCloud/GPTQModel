// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA contract for the SM89 MDBF v1 inference kernels.
//
// The packed sign buffers and FP16 envelopes are authoritative.  Every
// operation writes into caller-owned scratch and leaves no decoded factor or
// expanded weight alive after the call.  Small batches use fused decode+GEMV
// kernels; large batches use native factor decode plus cuBLAS GEMMs.

#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

enum mdbf_sm89_dtype {
    MDBF_SM89_DTYPE_F32 = 0,
    MDBF_SM89_DTYPE_F16 = 1,
    MDBF_SM89_DTYPE_BF16 = 2,
};

extern "C" {

// Decode one factor into FP32 scratch [rows, rank].
cudaError_t mdbf_sm89_decode_fp32(
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    float* out,
    cudaStream_t stream);

// Decode one factor into FP16 high and residual components.  Both outputs have
// shape [rows, rank]; `out_hi + out_lo` reconstructs the FP32 factor to roughly
// 22 significand bits.
cudaError_t mdbf_sm89_decode_pair(
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t rows,
    int64_t rank,
    int envelopes,
    __half* out_hi,
    __half* out_lo,
    cudaStream_t stream);

// Split an FP32 tensor into FP16 high and residual components.
cudaError_t mdbf_sm89_split_pair(
    const float* src,
    __half* out_hi,
    __half* out_lo,
    int64_t total,
    cudaStream_t stream);

// Compute the largest absolute FP32 value into `out[0]`.
cudaError_t mdbf_sm89_absmax(
    const float* src,
    float* out,
    int64_t total,
    cudaStream_t stream);

// Scale an FP32 tensor into the safe FP16 range, then split it into FP16
// high/low components.  `scale_out[0]` stores the applied scale and
// `scale_out[1]` its reciprocal.
cudaError_t mdbf_sm89_split_or_accumulate(
    const float* projection, const float* max_abs, const uint8_t* signs,
    const __half* row_env, const __half* rank_env, float* output,
    __half* high, __half* low, int64_t rows, int64_t columns, int64_t rank,
    int64_t envelopes, bool first, cudaStream_t stream);

// Fused decode + GEMV for small batches:
//   partial[split, m, rank] = sum over the split's K slice of
//                             X[m, k] * decode(V)[k, rank].
// `x` and `out` use the dtype code above.  The caller must provide split_k
// partial slices; a deterministic reduction kernel sums them into Z.
cudaError_t mdbf_sm89_gemv_xv(
    const void* x,
    int dtype,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t k,
    int64_t rank,
    int envelopes,
    float* partial,
    int split_k,
    cudaStream_t stream);

// Deterministically sum [split, m, rank] partials into [m, rank].
cudaError_t mdbf_sm89_reduce_partials(
    const float* partial,
    float* out,
    int64_t m,
    int64_t rank,
    int split_k,
    cudaStream_t stream);

// Fused decode + GEMV for the second stage:
//   out_acc[m, n] += (or =) sum over rank of Z[m, rank] * decode(U)[n, rank].
cudaError_t mdbf_sm89_gemv_zu(
    const float* z,
    const uint8_t* signs,
    const __half* row_envelopes,
    const __half* rank_envelopes,
    int64_t m,
    int64_t n,
    int64_t rank,
    int envelopes,
    float* out_acc,
    bool accumulate,
    cudaStream_t stream);

// Add optional FP32 bias to the FP32 accumulator and cast once to the output
// dtype (FP16/BF16/FP32).
cudaError_t mdbf_sm89_epilogue(
    const float* acc,
    const float* bias,
    void* out,
    int dtype,
    int64_t m,
    int64_t n,
    cudaStream_t stream);

}  // extern "C"
