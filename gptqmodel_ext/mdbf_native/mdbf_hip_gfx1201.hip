// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Native HIP decode kernels for MDBF v1 on AMD RDNA4 (gfx1200/gfx1201).
// Packed sign/envelope buffers remain the only persistent weight storage;
// decoded factors are temporary per-call tensors consumed by the Torch
// binding and released before it returns.

#include "mdbf_hip_gfx1201.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int kThreads = 256;
constexpr int kItemsPerThread = 4;
constexpr int kFastThreads = 128;
constexpr int kFastItems = 8;
constexpr int kFastBlockItems = kFastThreads * kFastItems;

__device__ __forceinline__ float half_bits_to_float(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ uint32_t pack_half_bits(__half a, __half b) {
    return static_cast<uint32_t>(__half_as_ushort(a)) |
           (static_cast<uint32_t>(__half_as_ushort(b)) << 16);
}

template <int ENVELOPES>
__device__ __forceinline__ float factor_amplitude_fixed(
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env,
    int64_t row,
    int64_t col) {
    float acc = 0.0f;
    const int64_t row_base = row * ENVELOPES;
    const int64_t col_base = col * ENVELOPES;
#pragma unroll
    for (int e = 0; e < ENVELOPES; ++e) {
        acc += __half2float(row_env[row_base + e]) * __half2float(rank_env[col_base + e]);
    }
    return acc;
}

__device__ __forceinline__ float factor_amplitude_dynamic(
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env,
    int64_t row,
    int64_t col,
    int64_t envelopes) {
    float acc = 0.0f;
    const int64_t row_base = row * envelopes;
    const int64_t col_base = col * envelopes;
    for (int64_t e = 0; e < envelopes; ++e) {
        acc += __half2float(row_env[row_base + e]) * __half2float(rank_env[col_base + e]);
    }
    return acc;
}

// Specialised two-envelope decode.  The rank envelope pair for each column is
// one uint32; four columns fit in a uint4, so a 128-thread block handles 1024
// columns with coalesced loads and 16-byte stores.  Rows are the grid.y axis,
// so the hot loop has no integer division.
__global__ void decode_f32_e2_fast_kernel(
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env,
    int64_t rows,
    int64_t rank_size,
    float* __restrict__ out) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    if (row >= rows) return;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * kFastBlockItems +
                         static_cast<int64_t>(threadIdx.x) * kFastItems;
    if (col0 + kFastItems > rank_size) return;
    const int64_t row_offset = row * rank_size;
    const uint32_t row_bits = *reinterpret_cast<const uint32_t*>(row_env + row * 2);
    const float r0 = half_bits_to_float(row_bits & 0xffffu);
    const float r1 = half_bits_to_float(row_bits >> 16);
    const uint8_t sign_byte = signs[(row_offset + col0) >> 3];

    float values[kFastItems];
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const uint4 packed = *reinterpret_cast<const uint4*>(rank_env + (col0 + chunk * 4) * 2);
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float c0 = half_bits_to_float(words[j] & 0xffffu);
            const float c1 = half_bits_to_float(words[j] >> 16);
            const float amp = r0 * c0 + r1 * c1;
            const int bit = chunk * 4 + j;
            values[bit] = ((sign_byte >> bit) & 1) ? -amp : amp;
        }
    }
    float* dst = out + row_offset + col0;
    *reinterpret_cast<float4*>(dst) = make_float4(values[0], values[1], values[2], values[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(values[4], values[5], values[6], values[7]);
}

__global__ void decode_f16_pair_e2_fast_kernel(
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env,
    int64_t rows,
    int64_t rank_size,
    __half* __restrict__ high,
    __half* __restrict__ low) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    if (row >= rows) return;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * kFastBlockItems +
                         static_cast<int64_t>(threadIdx.x) * kFastItems;
    if (col0 + kFastItems > rank_size) return;
    const int64_t row_offset = row * rank_size;
    const uint32_t row_bits = *reinterpret_cast<const uint32_t*>(row_env + row * 2);
    const float r0 = half_bits_to_float(row_bits & 0xffffu);
    const float r1 = half_bits_to_float(row_bits >> 16);
    const uint8_t sign_byte = signs[(row_offset + col0) >> 3];

    __half hi[kFastItems];
    __half lo[kFastItems];
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const uint4 packed = *reinterpret_cast<const uint4*>(rank_env + (col0 + chunk * 4) * 2);
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float c0 = half_bits_to_float(words[j] & 0xffffu);
            const float c1 = half_bits_to_float(words[j] >> 16);
            const float amp = r0 * c0 + r1 * c1;
            const int bit = chunk * 4 + j;
            const float value = ((sign_byte >> bit) & 1) ? -amp : amp;
            const __half h = __float2half_rn(value);
            hi[bit] = h;
            lo[bit] = __float2half_rn(value - __half2float(h));
        }
    }
    uint4 hi_vec;
    hi_vec.x = pack_half_bits(hi[0], hi[1]);
    hi_vec.y = pack_half_bits(hi[2], hi[3]);
    hi_vec.z = pack_half_bits(hi[4], hi[5]);
    hi_vec.w = pack_half_bits(hi[6], hi[7]);
    uint4 lo_vec;
    lo_vec.x = pack_half_bits(lo[0], lo[1]);
    lo_vec.y = pack_half_bits(lo[2], lo[3]);
    lo_vec.z = pack_half_bits(lo[4], lo[5]);
    lo_vec.w = pack_half_bits(lo[6], lo[7]);
    *reinterpret_cast<uint4*>(high + row_offset + col0) = hi_vec;
    *reinterpret_cast<uint4*>(low + row_offset + col0) = lo_vec;
}

template <int ENVELOPES, bool FIXED>
__global__ void decode_f32_kernel(
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env,
    int64_t rows,
    int64_t rank_size,
    int64_t envelopes,
    float* __restrict__ out) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    if (row >= rows) return;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * blockDim.x * kItemsPerThread +
                         static_cast<int64_t>(threadIdx.x) * kItemsPerThread;
    const int64_t row_offset = row * rank_size;
#pragma unroll
    for (int j = 0; j < kItemsPerThread; ++j) {
        const int64_t col = col0 + j;
        if (col >= rank_size) break;
        const float amp = FIXED
            ? factor_amplitude_fixed<ENVELOPES>(row_env, rank_env, row, col)
            : factor_amplitude_dynamic(row_env, rank_env, row, col, envelopes);
        const int64_t idx = row_offset + col;
        const uint8_t byte = signs[idx >> 3];
        const bool negative = ((byte >> (idx & 7)) & 1) != 0;
        out[idx] = negative ? -amp : amp;
    }
}

template <int ENVELOPES, bool FIXED>
__global__ void decode_f16_pair_kernel(
    const uint8_t* __restrict__ signs,
    const __half* __restrict__ row_env,
    const __half* __restrict__ rank_env,
    int64_t rows,
    int64_t rank_size,
    int64_t envelopes,
    __half* __restrict__ high,
    __half* __restrict__ low) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    if (row >= rows) return;
    const int64_t col0 = static_cast<int64_t>(threadIdx.x) * kItemsPerThread +
                         static_cast<int64_t>(blockDim.x) * blockIdx.x * kItemsPerThread;
    const int64_t row_offset = row * rank_size;
#pragma unroll
    for (int j = 0; j < kItemsPerThread; ++j) {
        const int64_t col = col0 + j;
        if (col >= rank_size) break;
        const float amp = FIXED
            ? factor_amplitude_fixed<ENVELOPES>(row_env, rank_env, row, col)
            : factor_amplitude_dynamic(row_env, rank_env, row, col, envelopes);
        const int64_t idx = row_offset + col;
        const uint8_t byte = signs[idx >> 3];
        const bool negative = ((byte >> (idx & 7)) & 1) != 0;
        const float value = negative ? -amp : amp;
        const __half h = __float2half_rn(value);
        high[idx] = h;
        low[idx] = __float2half_rn(value - __half2float(h));
    }
}

__global__ void split_f32_to_f16_kernel(
    const float* __restrict__ input,
    int64_t total,
    __half* __restrict__ high,
    __half* __restrict__ low) {
    const int64_t idx = static_cast<int64_t>(threadIdx.x) + static_cast<int64_t>(blockDim.x) * blockIdx.x;
    if (idx >= total) return;
    const float value = input[idx];
    const __half hi = __float2half_rn(value);
    high[idx] = hi;
    low[idx] = __float2half_rn(value - __half2float(hi));
}

__global__ void absmax_kernel(
    const float* __restrict__ input,
    float* __restrict__ out,
    int64_t total) {
    __shared__ float smem[kThreads];
    const int tid = static_cast<int>(threadIdx.x);
    float local = 0.0f;
    const int64_t stride =
        static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
         idx < total; idx += stride) {
        local = fmaxf(local, fabsf(input[idx]));
    }
    smem[tid] = local;
    __syncthreads();
    for (int step = kThreads / 2; step > 0; step >>= 1) {
        if (tid < step) {
            smem[tid] = fmaxf(smem[tid], smem[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMax(
            reinterpret_cast<unsigned int*>(out),
            __float_as_uint(smem[0]));
    }
}

__global__ void split_f32_to_f16_scaled_kernel(
    const float* __restrict__ input,
    const float* __restrict__ max_abs,
    int64_t total,
    __half* __restrict__ high,
    __half* __restrict__ low,
    float* __restrict__ scale_out,
    float limit) {
    const float maximum = max_abs[0];
    const float scale = maximum > limit ? limit / maximum : 1.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
        scale_out[1] = 1.0f / scale;
    }
    const int64_t idx = static_cast<int64_t>(threadIdx.x) +
                        static_cast<int64_t>(blockDim.x) * blockIdx.x;
    if (idx >= total) return;
    const float value = input[idx] * scale;
    const __half hi = __float2half_rn(value);
    high[idx] = hi;
    low[idx] = __float2half_rn(value - __half2float(hi));
}

template <typename T>
__global__ void epilogue_kernel(
    const float* __restrict__ accum,
    const float* __restrict__ bias,
    const float* __restrict__ inv_scale,
    int64_t rows,
    int64_t cols,
    T* __restrict__ out) {
    const int64_t idx = static_cast<int64_t>(threadIdx.x) + static_cast<int64_t>(blockDim.x) * blockIdx.x;
    const int64_t total = rows * cols;
    if (idx >= total) return;
    float value = accum[idx];
    if (inv_scale != nullptr) value *= inv_scale[0];
    if (bias != nullptr) value += bias[idx % cols];
    if constexpr (std::is_same<T, float>::value) {
        out[idx] = value;
    } else if constexpr (std::is_same<T, __half>::value) {
        out[idx] = __float2half_rn(value);
    } else {
        out[idx] = __float2bfloat16(value);
    }
}

int64_t div_round_up(int64_t value, int64_t divisor) {
    return (value + divisor - 1) / divisor;
}

template <int ENVELOPES>
void launch_decode_f32_fixed(
    const uint8_t* signs, const __half* row_env, const __half* rank_env,
    int64_t rows, int64_t rank_size, float* out, hipStream_t stream) {
    const dim3 grid(
        static_cast<unsigned>(div_round_up(rank_size, kThreads * kItemsPerThread)),
        static_cast<unsigned>(rows));
    decode_f32_kernel<ENVELOPES, true><<<grid, kThreads, 0, stream>>>(
        signs, row_env, rank_env, rows, rank_size, ENVELOPES, out);
}

template <int ENVELOPES>
void launch_decode_f16_pair_fixed(
    const uint8_t* signs, const __half* row_env, const __half* rank_env,
    int64_t rows, int64_t rank_size, __half* high, __half* low, hipStream_t stream) {
    const dim3 grid(
        static_cast<unsigned>(div_round_up(rank_size, kThreads * kItemsPerThread)),
        static_cast<unsigned>(rows));
    decode_f16_pair_kernel<ENVELOPES, true><<<grid, kThreads, 0, stream>>>(
        signs, row_env, rank_env, rows, rank_size, ENVELOPES, high, low);
}

void launch_decode_f32_dynamic(
    const uint8_t* signs, const __half* row_env, const __half* rank_env,
    int64_t rows, int64_t rank_size, int64_t envelopes, float* out, hipStream_t stream) {
    const dim3 grid(
        static_cast<unsigned>(div_round_up(rank_size, kThreads * kItemsPerThread)),
        static_cast<unsigned>(rows));
    decode_f32_kernel<0, false><<<grid, kThreads, 0, stream>>>(
        signs, row_env, rank_env, rows, rank_size, envelopes, out);
}

void launch_decode_f16_pair_dynamic(
    const uint8_t* signs, const __half* row_env, const __half* rank_env,
    int64_t row_count, int64_t rank_size, int64_t envelopes,
    __half* high, __half* low, hipStream_t stream) {
    const dim3 grid(
        static_cast<unsigned>(div_round_up(rank_size, kThreads * kItemsPerThread)),
        static_cast<unsigned>(row_count));
    decode_f16_pair_kernel<0, false><<<grid, kThreads, 0, stream>>>(
        signs, row_env, rank_env, row_count, rank_size, envelopes, high, low);
}

}  // namespace

extern "C" {

hipError_t mdbf_hip_decode_f32(
    const uint8_t* signs,
    const void* row_env,
    const void* rank_env,
    int64_t row_count,
    int64_t rank_size,
    int64_t envelopes,
    float* out,
    hipStream_t stream) {
    if (row_count < 0 || rank_size <= 0 || envelopes <= 0 ||
        signs == nullptr || row_env == nullptr || rank_env == nullptr || out == nullptr) {
        return hipErrorInvalidValue;
    }
    if (row_count == 0) return hipSuccess;
    const __half* rows = reinterpret_cast<const __half*>(row_env);
    const __half* ranks = reinterpret_cast<const __half*>(rank_env);
    if (envelopes == 2 && (rank_size % kFastItems) == 0) {
        const dim3 grid(
            static_cast<unsigned>(div_round_up(rank_size, kFastBlockItems)),
            static_cast<unsigned>(row_count));
        decode_f32_e2_fast_kernel<<<grid, kFastThreads, 0, stream>>>(
            signs, rows, ranks, row_count, rank_size, out);
        return hipGetLastError();
    }
    switch (envelopes) {
        case 1:
            launch_decode_f32_fixed<1>(signs, rows, ranks, row_count, rank_size, out, stream);
            break;
        case 2:
            launch_decode_f32_fixed<2>(signs, rows, ranks, row_count, rank_size, out, stream);
            break;
        case 3:
            launch_decode_f32_fixed<3>(signs, rows, ranks, row_count, rank_size, out, stream);
            break;
        case 4:
            launch_decode_f32_fixed<4>(signs, rows, ranks, row_count, rank_size, out, stream);
            break;
        default:
            launch_decode_f32_dynamic(signs, rows, ranks, row_count, rank_size,
                                      envelopes, out, stream);
            break;
    }
    return hipGetLastError();
}

hipError_t mdbf_hip_decode_f16_pair(
    const uint8_t* signs,
    const void* row_env,
    const void* rank_env,
    int64_t row_count,
    int64_t rank_size,
    int64_t envelopes,
    void* high,
    void* low,
    hipStream_t stream) {
    if (row_count < 0 || rank_size <= 0 || envelopes <= 0 ||
        signs == nullptr || row_env == nullptr || rank_env == nullptr ||
        high == nullptr || low == nullptr) {
        return hipErrorInvalidValue;
    }
    if (row_count == 0) return hipSuccess;
    const __half* rows = reinterpret_cast<const __half*>(row_env);
    const __half* ranks = reinterpret_cast<const __half*>(rank_env);
    __half* high_ptr = reinterpret_cast<__half*>(high);
    __half* low_ptr = reinterpret_cast<__half*>(low);
    if (envelopes == 2 && (rank_size % kFastItems) == 0) {
        const dim3 grid(
            static_cast<unsigned>(div_round_up(rank_size, kFastBlockItems)),
            static_cast<unsigned>(row_count));
        decode_f16_pair_e2_fast_kernel<<<grid, kFastThreads, 0, stream>>>(
            signs, rows, ranks, row_count, rank_size, high_ptr, low_ptr);
        return hipGetLastError();
    }
    switch (envelopes) {
        case 1:
            launch_decode_f16_pair_fixed<1>(signs, rows, ranks, row_count,
                                            rank_size, high_ptr, low_ptr, stream);
            break;
        case 2:
            launch_decode_f16_pair_fixed<2>(signs, rows, ranks, row_count,
                                            rank_size, high_ptr, low_ptr, stream);
            break;
        case 3:
            launch_decode_f16_pair_fixed<3>(signs, rows, ranks, row_count,
                                            rank_size, high_ptr, low_ptr, stream);
            break;
        case 4:
            launch_decode_f16_pair_fixed<4>(signs, rows, ranks,
                                            row_count, rank_size,
                                            high_ptr, low_ptr, stream);
            break;
        default:
            launch_decode_f16_pair_dynamic(signs, rows, ranks, row_count,
                                           rank_size, envelopes, high_ptr, low_ptr, stream);
            break;
    }
    return hipGetLastError();
}

hipError_t mdbf_hip_epilogue(
    const float* accum,
    const float* bias,
    int64_t rows,
    int64_t cols,
    int dtype,
    void* out,
    const float* inv_scale,
    hipStream_t stream) {
    if (rows < 0 || cols <= 0 || accum == nullptr || out == nullptr) return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;
    const int64_t total = rows * cols;
    const unsigned blocks = static_cast<unsigned>(div_round_up(total, kThreads));
    switch (dtype) {
        case MDBF_NATIVE_DTYPE_F32:
            epilogue_kernel<float><<<blocks, kThreads, 0, stream>>>(
                accum, bias, inv_scale, rows, cols,
                reinterpret_cast<float*>(out));
            break;
        case MDBF_NATIVE_DTYPE_F16:
            epilogue_kernel<__half><<<blocks, kThreads, 0, stream>>>(
                accum, bias, inv_scale, rows, cols,
                reinterpret_cast<__half*>(out));
            break;
        case MDBF_NATIVE_DTYPE_BF16:
            epilogue_kernel<__hip_bfloat16><<<blocks, kThreads, 0, stream>>>(
                accum, bias, inv_scale, rows, cols,
                reinterpret_cast<__hip_bfloat16*>(out));
            break;
        default:
            return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

hipError_t mdbf_hip_split_f32_to_f16(
    const float* input,
    int64_t total,
    void* high,
    void* low,
    hipStream_t stream) {
    if (total < 0 || input == nullptr || high == nullptr || low == nullptr) {
        return hipErrorInvalidValue;
    }
    if (total == 0) return hipSuccess;
    const unsigned blocks = static_cast<unsigned>(div_round_up(total, kThreads));
    split_f32_to_f16_kernel<<<blocks, kThreads, 0, stream>>>(
        input, total,
        reinterpret_cast<__half*>(high),
        reinterpret_cast<__half*>(low));
    return hipGetLastError();
}

hipError_t mdbf_hip_absmax(
    const float* input,
    float* out,
    int64_t total,
    hipStream_t stream) {
    if (total < 0 || input == nullptr || out == nullptr) {
        return hipErrorInvalidValue;
    }
    if (total == 0) return hipSuccess;
    hipError_t status = hipMemsetAsync(out, 0, sizeof(float), stream);
    if (status != hipSuccess) return status;
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>(div_round_up(total, kThreads), 65535));
    absmax_kernel<<<blocks, kThreads, 0, stream>>>(input, out, total);
    return hipGetLastError();
}

hipError_t mdbf_hip_split_f32_to_f16_scaled(
    const float* input,
    const float* max_abs,
    int64_t total,
    void* high,
    void* low,
    float* scale_out,
    hipStream_t stream) {
    if (total < 0 || input == nullptr || max_abs == nullptr ||
        high == nullptr || low == nullptr || scale_out == nullptr) {
        return hipErrorInvalidValue;
    }
    if (total == 0) return hipSuccess;
    const unsigned blocks = static_cast<unsigned>(div_round_up(total, kThreads));
    split_f32_to_f16_scaled_kernel<<<blocks, kThreads, 0, stream>>>(
        input, max_abs, total,
        reinterpret_cast<__half*>(high),
        reinterpret_cast<__half*>(low),
        scale_out, 32768.0f);
    return hipGetLastError();
}

}  // extern "C"
