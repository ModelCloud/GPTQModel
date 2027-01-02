// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Contract: docs/leapquant.md#state-kernel-contracts

using Index = long long;

__device__ float half_value(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

#if BUF == 0
using Buffer = float;
__device__ float read_buffer(float x) { return x; }
#else
using Buffer = unsigned short;
__device__ float read_buffer(Buffer h) {
#if BUF == 1
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
#else
    return __uint_as_float(unsigned(h) << 16);
#endif
}
#endif

__device__ float factor_product(
    const unsigned short* factors_key,
    const unsigned short* factors_value,
    int head,
    int key,
    int value,
    int key_dim,
    int value_dim,
    int rank
) {
    const unsigned short* key_row = factors_key + (head * key_dim + key) * rank;
    const unsigned short* value_row = factors_value + (head * value_dim + value) * rank;
    float product = 0.f;
    for (int r = 0; r < rank; ++r) {
        product += half_value(key_row[r]) * half_value(value_row[r]);
    }
    return product;
}

__device__ int decode(const unsigned char* codes, Index row, int value, int value_dim, int bits) {
    if (bits == 8) return (signed char)codes[row * value_dim + value];
    if (bits == 4) {
        unsigned raw = codes[row * ((value_dim + 1) / 2) + value / 2] >> ((value & 1) * 4);
        return int((raw & 15) ^ 8) - 8;
    }
    const int stride = ((value_dim + 3) / 4) * 3;
    int position = value * 6 / 8;
    int shift = value * 6 % 8;
    const unsigned char* pointer = codes + row * stride + position;
    unsigned raw = pointer[0] | (shift > 2 ? unsigned(pointer[1]) << 8 : 0);
    return int(((raw >> shift) & 63) ^ 32) - 32;
}

// Materialize the packed checkpoint and replay buffered updates in one pass.
extern "C" __global__ void cutlass_leapquant_replay(
    const unsigned short* factors_key,
    const unsigned short* factors_value,
    const unsigned char* codes,
    const float* key_scale,
    const float* value_scale,
    const Buffer* buffer_keys,
    const Buffer* buffer_updates,
    const float* buffer_alpha,
    float* out,
    int batch,
    int heads,
    int key_dim,
    int value_dim,
    int rank,
    int window,
    int gate_dim,
    int window_count,
    int bits,
    float qmax
) {
    Index total = (Index)batch * heads * key_dim * value_dim;
    Index index = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) return;
    int value = index % value_dim;
    Index cursor = index / value_dim;
    int key = cursor % key_dim;
    cursor /= key_dim;
    int head_in_batch = cursor % heads;
    int batch_index = cursor / heads;
    int head = batch_index * heads + head_in_batch;
    Index row = (Index)head * key_dim + key;

    float state = factor_product(
        factors_key, factors_value, head, key, value, key_dim, value_dim, rank
    );
    int code = decode(codes, row, value, value_dim, bits);
    float residual = __fmul_rn(float(code), __fdiv_rn(1.0f, qmax));
    residual = __fmul_rn(residual, value_scale[(Index)head * value_dim + value]);
    residual = __fmul_rn(residual, key_scale[(Index)head * key_dim + key]);
    state = __fadd_rn(state, residual);

    for (int token = 0; token < window_count; ++token) {
        Index slot = (Index)head * window + token;
        float decay = buffer_alpha[slot * gate_dim + (gate_dim == 1 ? 0 : key)];
        float key_value = read_buffer(buffer_keys[slot * key_dim + key]);
        float update_value = read_buffer(buffer_updates[slot * value_dim + value]);
        state = __fmul_rn(state, decay);
        state = __fadd_rn(state, __fmul_rn(key_value, update_value));
    }
    out[index] = state;
}
