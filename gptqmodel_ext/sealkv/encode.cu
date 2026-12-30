// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;
constexpr int states = 1 << (10 - B);
constexpr int branches = 1 << B;
constexpr int count = states / 32;
constexpr int choice_bits = B == 2 ? 2 : 4;
using Trace = unsigned short;
// A 16-bit trace entry holds two coordinates for the 64-state trellis.
constexpr int coords_per_entry = B == 4 ? 2 : 1;

__device__ void encode(const float* input, const float* book, unsigned char* output) {
    // One warp owns a row. Each lane carries every 32nd state in registers.
    __shared__ Trace trace[D / coords_per_entry][32];
    const int lane = threadIdx.x;
    float values[count][branches], errors[count] = {};
    #pragma unroll
    for (int j = 0; j < count; ++j)
        for (int i = 0; i < branches; ++i) values[j][i] = book[lane + 32 * j + states * i];
    unsigned boundary = 0;
    constexpr int warm = 10 / B + 1;
    unsigned packed = 0;
    #pragma unroll 1
    for (int step = 0; step < warm + D; ++step) {
        int col = (step < warm ? warm : warm + D) - step - 1;
        float x = input[col];
        float next[count];
        unsigned choices = 0;
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            float minimum = __uint_as_float(0x7f800000u);
            unsigned winner = 0;
            #pragma unroll
            for (int i = 0; i < branches; ++i) {
                // State s reads the cost at (branch * states + s) >> B.
                // The register index is static and only the lane needs a shuffle.
                int src = (i * states + j * 32 + lane) >> B;
                float prior = __shfl_sync(0xffffffff, errors[(i * count + j) >> B], src & 31);
                float diff = values[j][i] - x;
                float cost = prior + diff * diff;
                if (cost < minimum) winner = i;
                minimum = fminf(minimum, cost);
            }
            next[j] = minimum;
            choices |= winner << (j * choice_bits);
        }
        if (step == warm - 1) {
            // Costs are nonnegative. Break ties by lowest boundary state.
            float best = next[0];
            unsigned state = lane;
            #pragma unroll
            for (int j = 1; j < count; ++j) {
                if (next[j] < best) state = lane + 32 * j;
                best = fminf(best, next[j]);
            }
            unsigned low = __reduce_min_sync(0xffffffff, __float_as_uint(best));
            boundary = __reduce_min_sync(0xffffffff, __float_as_uint(best) == low ? state : ~0u);
            #pragma unroll
            for (int j = 0; j < count; ++j)
                next[j] = lane + 32 * j == boundary ? 0.f : __uint_as_float(0x7f800000u);
        } else if (step >= warm) {
            packed = (packed << (count * choice_bits)) | choices;
            if (col % coords_per_entry == 0) trace[col / coords_per_entry][lane] = packed;
        }
        #pragma unroll
        for (int j = 0; j < count; ++j) errors[j] = next[j];
    }
    __syncwarp();
    // Trace forward from the warm-up boundary, emitting eight symbols at a time.
    unsigned state = boundary;
    for (int group = 0; group < D / 8; ++group) {
        unsigned word = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            word |= (state & (branches - 1)) << (i * B);
            unsigned choices = __shfl_sync(0xffffffff, unsigned(trace[(group * 8 + i) / coords_per_entry][lane]), state & 31);
            unsigned choice = choices >> ((i % coords_per_entry * count + state / 32) * choice_bits);
            state = ((choice & (branches - 1)) * states + state) >> B;
        }
        if (lane < B) output[group * B + lane] = word >> (8 * lane);
    }
}

extern "C" __global__ void cutlass_sealkv_encode(const float* rows, const float* book, unsigned char* out) {
    Index row = blockIdx.x;
    encode(rows + row * D, book, out + row * (D * B / 8));
}
