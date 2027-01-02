// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// One unpadded stream per row. Keys and values stay in their original BF16 layout.
using Word = unsigned short;
__device__ float load(Word x) { return __uint_as_float(unsigned(x) << 16); }
__device__ Word narrow(float x) {
    Word y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}

// Save the first token's rotary phase and average both keys on completion.
extern "C" __global__ void cutlass_index_pool(
    const long long* position, const Word* history, Word* tail, Word* pooled,
    const Word* k, const Word* v, Word* keys, Word* values, int capacity) {
    int b = blockIdx.x, i = threadIdx.x, t = *position;
    if (t < 0 || t >= capacity) return;
    int j = b * 128 + i;
    Word x = history[j];
    if (!(t & 1)) tail[j] = x;
    pooled[j] = i < 64 ? narrow((load(tail[j]) + load(x)) * .5f) : tail[j];
    int slot = ((b * 2 + i / 64) * capacity + t) * 64 + i % 64;
    keys[slot] = k[j];
    values[slot] = v[j];
}

struct Best {
    float score;
    int group;
    __device__ bool before(Best x) const {
        return score > x.score || (score == x.score && group < x.group);
    }
};
__device__ void insert(Best& a, Best& b, Best x) {
    if (x.before(a)) { b = a; a = x; }
    else if (x.before(b)) b = x;
}

// Each warp scans a disjoint stripe of completed groups. The newest
// center bypasses global memory until this launch has finished.
extern "C" __global__ void cutlass_index_rank(
    const long long* position, const Word* query, const Word* current,
    Word* centers, Best* partial, int capacity) {
    int b = blockIdx.y, t = *position, lane = threadIdx.x % 32;
    if (t < 0 || t >= capacity) return;
    int warp = blockIdx.x * 8 + threadIdx.x / 32;
    int count = (t + 1) / 2;
    centers += b * (capacity / 2) * 64;
    current += b * 64;
    if ((t & 1) && !warp) {
        centers[(count - 1) * 64 + lane] = current[lane];
        centers[(count - 1) * 64 + lane + 32] = current[lane + 32];
    }
    query += b * 128 + lane;
    Best a{-1, -1}, c{-1, -1};
    for (int i = warp; i < count; i += gridDim.x * 8) {
        const Word* p = ((t & 1) && i == count - 1 ? current : centers + i * 64) + lane;
        float x = load(p[0]), y = load(p[32]);
        float u = x * load(query[0]) + y * load(query[32]);
        float v = x * load(query[64]) + y * load(query[96]);
        #pragma unroll
        for (int d = 16; d; d /= 2) {
            u += __shfl_down_sync(0xffffffff, u, d);
            v += __shfl_down_sync(0xffffffff, v, d);
        }
        if (!lane) insert(a, c, {fmaxf(u, 0.f) + fmaxf(v, 0.f), i});
    }
    if (!lane) {
        int dst = 2 * (b * gridDim.x * 8 + warp);
        partial[dst] = a;
        partial[dst + 1] = c;
    }
}

extern "C" __global__ void cutlass_index_select(
    const long long* position, const Best* partial,
#if COMPACT_KV
    const Word* keys, const Word* values, Word* k, Word* v,
#endif
    unsigned char* allowed, int capacity) {
    int b = blockIdx.x, t = *position, i = threadIdx.x;
    if (t < 0 || t >= capacity) return;
    __shared__ Best winners[512];
    partial += b * 512;
    winners[i] = partial[i];
    winners[i + 256] = partial[i + 256];
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (i < step) {
            Best a = winners[2*i], c = winners[2*i+1];
            insert(a, c, winners[2*(i+step)]);
            insert(a, c, winners[2*(i+step)+1]);
            winners[2*i] = a;
            winners[2*i+1] = c;
        }
        __syncthreads();
    }
    int first = min(winners[0].group, winners[1].group);
    int last = max(winners[0].group, winners[1].group);
#if COMPACT_KV
    // Emit complete pairs in sequence order and one masked or live tail.
    for (int j = i; j < 640; j += 256) {
        int slot = (j / 64) % 5;
        int group = slot < 2 ? first : last;
        int src = slot == 4 ? ((t & 1) ? -1 : t) : 2 * group + slot % 2;
        if (j < 320 && j % 64 == 0) allowed[b * 5 + slot] = src >= 0;
        int dest = b * 640 + j;
        int index = ((b * 2 + j / 320) * capacity + src) * 64 + j % 64;
        k[dest] = src < 0 ? 0 : keys[index];
        v[dest] = src < 0 ? 0 : values[index];
    }
#else
    for (int j = i; j < capacity; j += 256)
        allowed[b * capacity + j] = j / 2 == first || j / 2 == last || (j == t && !(t & 1));
#endif
}
