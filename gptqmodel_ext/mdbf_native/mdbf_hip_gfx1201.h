// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Native HIP MDBF v1 decode and epilogue contract for AMD RDNA4 (gfx1200/
// gfx1201).  The packed mdbf_v1 buffers remain authoritative; decoded factors
// are per-call scratch and are never retained.  Dense multiplies are issued
// through ATen's rocBLAS dispatch in the Torch binding so BF16/FP32 output
// rounding matches the Torch oracle.

#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

enum mdbf_native_dtype {
    MDBF_NATIVE_DTYPE_F32 = 0,
    MDBF_NATIVE_DTYPE_F16 = 1,
    MDBF_NATIVE_DTYPE_BF16 = 2,
};

extern "C" {

hipError_t mdbf_hip_decode_f32(
    const uint8_t* signs,
    const void* row_env,
    const void* rank_env,
    int64_t rows,
    int64_t rank_size,
    int64_t envelopes,
    float* out,
    hipStream_t stream);

hipError_t mdbf_hip_decode_f16_pair(
    const uint8_t* signs,
    const void* row_env,
    const void* rank_env,
    int64_t rows,
    int64_t rank_size,
    int64_t envelopes,
    void* high,
    void* low,
    hipStream_t stream);

hipError_t mdbf_hip_split_f32_to_f16(
    const float* input,
    int64_t total,
    void* high,
    void* low,
    hipStream_t stream);

hipError_t mdbf_hip_absmax(
    const float* input,
    float* out,
    int64_t total,
    hipStream_t stream);

hipError_t mdbf_hip_split_or_accumulate(
    const float* projection, const float* max_abs, const uint8_t* signs,
    const void* row_env, const void* rank_env, float* output,
    void* high, void* low, int64_t rows, int64_t columns, int64_t rank,
    int64_t envelopes, bool first, hipStream_t stream);

hipError_t mdbf_hip_epilogue(
    const float* accum,
    const float* bias,
    int64_t rows,
    int64_t cols,
    int dtype,
    void* out,
    hipStream_t stream);

}  // extern "C"
