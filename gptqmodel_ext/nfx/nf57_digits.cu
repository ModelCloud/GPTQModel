// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Signed base-128 NF57 digit panels. See gptqmodel_ext/nfx/README.md.
extern "C" __global__ void cutlass_split(const unsigned long long* x, signed char* digits,
                                          int* invalid, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    auto bits = x[idx];
    auto mag = bits & 0x7fffffffffffffffULL;
    int exponent = int(mag >> 52);
    if (mag && (exponent < 995 || exponent > 1026)) atomicOr(invalid, 1);
    auto mantissa = mag ? (mag & 0xfffffffffffffULL) | (1ULL << 52) : 0;
    int shift = (exponent - 995) & 31;
    auto lo = mantissa << shift;
    unsigned hi = mantissa >> (56 - shift);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        int digit = (i < 8 ? lo >> (i * 7) : hi >> ((i - 8) * 7)) & 127;
        digits[i * count + idx] = (bits >> 63) ? -digit : digit;
    }
}

extern "C" __global__ void cutlass_combine(const int* products, double* out,
                                            int start, int rows, int width, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * width) return;
    int row = idx / width, col = idx % width;
    long long words[4] = {};
    int carry = 0;
    #pragma unroll
    for (int d = 0; d < 23; ++d) {
        // 12 * 8192 * 127^2 * 128/127 < 2^31 including carry.
        int sum = carry;
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            if (d >= i && d - i < 12)
                sum += products[((i * rows + row) * 12 + d - i) * width + col];
        }
        carry = sum >> 7;
        words[d/7] |= (sum & 127LL) << (7 * (d % 7));
    }
    words[3] += carry * 16384LL;
    bool neg = words[3] < 0, lower = false;
    double value = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        long long mag = neg ? -words[i] - lower : words[i];
        if (i < 3) mag &= (1LL << 49) - 1;
        lower |= words[i] != 0;
        value += double(mag) * __longlong_as_double((1023LL + 49 * i - 160) << 52);
    }
    out[row * total + start + col] = neg ? -value : value;
}
