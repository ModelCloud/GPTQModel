// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

// Check the compensated projection range without materializing activation limbs.
extern "C" __global__ void cutlass_nf28_flags(
        const float* input, int* flags, int width) {
    int row = blockIdx.x;
    bool unsafe = false;
    for (int k = threadIdx.x; k < width; k += blockDim.x) {
        int i = row * width + k;
        float x = input[i];
        unsigned mag = __float_as_uint(x) & 0x7fffffff;
        unsafe |= mag > 0x41700000 || (mag && mag < 0x32800000);
    }
    int bad = __syncthreads_or(unsafe);
    if (threadIdx.x == 0) flags[row] = bad;
}
