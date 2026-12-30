// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

using Index = long long;
__device__ float half_value(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

#if BUF == 0
using Buffer = float;
__device__ float read(float x) { return x; }
__device__ float rounded(float x) { return x; }
#else
using Buffer = unsigned short;
__device__ float read(Buffer h) {
    return BUF == 1 ? half_value(h) : __uint_as_float(unsigned(h) << 16);
}
__device__ Buffer rounded(float x) {
    Buffer h;
#if BUF == 1
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
#else
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
#endif
    return h;
}
#endif

__device__ int unpack(const unsigned char* codes, Index row, int v) {
#if BITS == 8
    return (signed char)codes[row * V + v];
#elif BITS == 4
    unsigned raw = codes[row * ((V + 1) / 2) + v / 2] >> ((v & 1) * 4);
    return int((raw & 15) ^ 8) - 8;
#else
    constexpr int stride = ((V + 3) / 4) * 3;
    int pos = v * 6 / 8, shift = v * 6 % 8;
    const auto ptr = codes + row * stride + pos;
    unsigned raw = ptr[0] | (shift > 2 ? unsigned(ptr[1]) << 8 : 0);
    return int(((raw >> shift) & 63) ^ 32) - 32;
#endif
}

constexpr int warps = 8;
__device__ float reduce(float v, float scratch[warps][32]) {
    int lane = threadIdx.x % 32;
    scratch[threadIdx.x / 32][lane] = v;
    __syncthreads();
    float result = 0;
    #pragma unroll
    for (int i = 0; i < warps; ++i) result += scratch[i][lane];
    __syncthreads();
    return result;
}

// Each block owns 32 value columns and splits the key reduction across warps.
extern "C" __global__ void cutlass_leapquant_step(
    const unsigned char* codes, const float* ks, const float* vs,
    const unsigned short* fk, const unsigned short* fv, const Buffer* keys,
    const Buffer* updates, const float* decay, const float* query,
    const float* key, const float* value, const float* alpha, const float* beta,
    float* out, Buffer* staged_key, Buffer* staged_update, float* next,
    int* bad, int count, int window) {
    constexpr int tiles = (V + 31) / 32, rows = (K + warps - 1) / warps;
    Index h = blockIdx.x / tiles;
    int tile = blockIdx.x % tiles, warp = threadIdx.x / 32;
    int v = tile * 32 + threadIdx.x % 32;
    Index hv = h * V + v;
    float state[rows] = {};
    if (v < V) {
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            int k = warp + i * warps;
            if (k >= K) break;
            Index hk = h * K + k;
            float comp = 0;
            #pragma unroll
            for (int r = 0; r < R; ++r)
                comp += half_value(fk[hk * R + r]) * half_value(fv[hv * R + r]);
            float x = unpack(codes, hk, v) / float((1 << (BITS - 1)) - 1);
            state[i] = x * ks[hk] * vs[hv] + comp;
        }
        for (int t = 0; t < count; ++t) {
            Index slot = h * window + t;
            float u = read(updates[slot * V + v]);
            #pragma unroll
            for (int i = 0; i < rows; ++i) {
                int k = warp + i * warps;
                if (k < K)
                    state[i] = state[i] * decay[slot * GATE + (GATE == 1 ? 0 : k)] + read(keys[slot * K + k]) * u;
            }
        }
    }
    float prediction = 0;
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        int k = warp + i * warps;
        if (k < K) {
            state[i] *= alpha[h * GATE + (GATE == 1 ? 0 : k)];
            prediction += state[i] * key[h * K + k];
        }
    }
    __shared__ float scratch[warps][32];
    prediction = reduce(prediction, scratch);
    float update = v < V ? beta[h] * (value[hv] - prediction) : 0.f;
    float output = 0;
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        int k = warp + i * warps;
        if (k < K) {
            Index hk = h * K + k;
            float x = state[i] + key[hk] * update;
            if (WRITE && v < V) next[hk * V + v] = x;
            output += x * query[hk];
        }
    }
    output = reduce(output, scratch);
    bool invalid = false;
    if (!warp && v < V) {
        Buffer u = rounded(update);
        out[hv] = output;
        staged_update[hv] = u;
        invalid = !isfinite(output) || !isfinite(read(u));
    }
    if (!tile && threadIdx.x < K) {
        Index hk = h * K + threadIdx.x;
        Buffer x = rounded(key[hk]);
        staged_key[hk] = x;
        invalid |= !isfinite(read(x));
    }
    int any_bad = __syncthreads_or(invalid);
    if (!threadIdx.x) bad[blockIdx.x] = any_bad;
}
