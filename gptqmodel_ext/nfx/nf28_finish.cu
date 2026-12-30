// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// NF28 compensated projection and GEMV. See gptqmodel_ext/nfx/README.md.
struct __align__(16) Pack { float lane[4]; };

// Callers allocate contiguous partial and output tensors with N divisible by 64.
// Split * M * N fits int32, including the largest qualifying Ada geometry.
extern "C" __global__ void cutlass_nf28_finish(
    const Pack* __restrict__ partials, const float* bias, Pack* __restrict__ y, int count, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    Pack values[SPLIT];
    #pragma unroll
    for (int i = 0; i < SPLIT; ++i) values[i] = partials[idx + i * count];
    // Preserve the 256-output Triton tile's FP32 order. Reduce even and odd
    // partitions independently with balanced trees before the final pair.
    #pragma unroll
    for (int step = 2; step < SPLIT; step *= 2) {
        #pragma unroll
        for (int i = 0; i < SPLIT; i += 2 * step) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    values[i+j].lane[t] += values[i+j+step].lane[t];
            }
        }
    }
    Pack result = values[0];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
#if SPLIT > 1
        result.lane[i] += values[1].lane[i];
#endif
        if (bias) result.lane[i] += bias[(idx % width) * 4 + i];
    }
    y[idx] = result;
}
