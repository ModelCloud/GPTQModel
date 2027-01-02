// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Contract: docs/leapquant.md#state-kernel-contracts

using Index = long long;

__device__ float half_value(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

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

// Compute one compensator product per state element. ``subtract`` selects
// ``source - product`` (in place when source == out) over the bare product.
extern "C" __global__ void cutlass_leapquant_combine(
    const unsigned short* factors_key,
    const unsigned short* factors_value,
    const float* source,
    float* out,
    int batch,
    int heads,
    int key_dim,
    int value_dim,
    int rank,
    int subtract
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
    float product = factor_product(
        factors_key, factors_value, head, key, value, key_dim, value_dim, rank
    );
    out[index] = subtract ? source[index] - product : product;
}
