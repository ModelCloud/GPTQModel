// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// NVRTC supplies WIDTH, BF16 and PACKED. Each warp owns two token
// positions per page. No workspace or unpacked page crosses the launch.
using Word = unsigned short;
using Byte = unsigned char;
constexpr int N = WIDTH / 32;
constexpr int Warps = 8;
#ifdef BATCHED
constexpr int Page = PAGE_SIZE;
constexpr int Splits = SPLIT_COUNT;
#else
constexpr int Page = 16;
#endif

__device__ float bf(Word value) {
    return __uint_as_float(unsigned(value) << 16);
}

__device__ float load(Word value) {
    if (BF16) return bf(value);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(value));
    return f;
}

__device__ Word rounded(float f) {
    Word value;
#if BF16
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(value) : "f"(f));
#else
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(value) : "f"(f));
#endif
    return value;
}

__device__ void hadamard(float (&x)[N]) {
    const int lane = threadIdx.x % 32;
    #pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            float other = __shfl_xor_sync(0xffffffff, x[j], bit);
            x[j] = other + ((lane & bit) ? -x[j] : x[j]);
        }
    }
    #pragma unroll
    for (int bit = 1; bit < N; bit *= 2) {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            if (!(j & bit)) {
                float a = x[j], b = x[j + bit];
                x[j] = a + b;
                x[j + bit] = a - b;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) x[j] *= rsqrtf(float(WIDTH));
}

__device__ float unpack(const void* base, const float* book, int heads, int h, int row, int d) {
    const Byte* codes = (const Byte*)base + row * (WIDTH / 2);
    const Byte* means = (const Byte*)base + heads * Page * (WIDTH / 2);
    const Word* steps = (const Word*)(means + heads * (WIDTH / 2));
    const Byte* mean = means + h * (WIDTH / 2);
    int i = d / 2, shift = (d % 2) * 4;
    // Tail-biting 10-bit window wraps within the current token.
    int pair = codes[i] | (codes[(i + 1) % (WIDTH / 2)] << 8);
    int level = ((mean[i] >> shift) & 15) - 8;
    return book[(pair >> shift) & 1023] * bf(steps[heads + row])
           + level * bf(steps[h]);
}

#ifdef BATCHED
// One table per layer, laid out as [batch, capacity, K/V]. The final
// pair points to the writable dense tail. Only earlier pages are packed.
extern "C" __global__ void cutlass_append_tail(
    const Word* keys, const Word* values, void* const* pages,
    const long long* positions, int capacity) {
    int b = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    int pos = positions[b];
    int src = (b * gridDim.x + h) * WIDTH + d;
    int dst = (h * Page + pos % Page) * WIDTH + d;
    auto pair = pages + 2 * (b * capacity + pos / Page);
    ((Word*)pair[0])[dst] = keys[src];
    ((Word*)pair[1])[dst] = values[src];
}

// Reduce independently normalized stripes with their log-sum-exp weights.
extern "C" __global__ void cutlass_combine_stripes(const float* parts, Word* result) {
    int head = blockIdx.x, d = threadIdx.x;
    const float* base = parts + head * Splits * (WIDTH + 2);
    float maximum = -__int_as_float(0x7f800000);
    for (int i = 0; i < Splits; ++i)
        maximum = fmaxf(maximum, base[i * (WIDTH + 2) + WIDTH]);
    float sum = 0, mass = 0;
    for (int i = 0; i < Splits; ++i) {
        const float* p = base + i * (WIDTH + 2);
        float weight = p[WIDTH + 1] * __expf(p[WIDTH] - maximum);
        if (weight > 0) {
            float next = mass + weight;
            sum = sum * (mass / next) + p[d] * (weight / next);
            mass = next;
        }
    }
    result[head * WIDTH + d] = rounded(sum);
}

extern "C" __global__ void cutlass_batch_attention(
    const Word* q, const void* const* table, const long long* positions,
    const float* signs, const float* book, float* partial, int capacity,
    float factor, int group) {
    int b = blockIdx.z;
    int count = positions[b] / Page, length = positions[b] % Page + 1;
    q += b * gridDim.x * WIDTH;
    table += b * capacity * 2;
    const Word* k = (const Word*)table[2 * count];
    const Word* v = (const Word*)table[2 * count + 1];
    constexpr int stride = WIDTH;
#else
extern "C" __global__ void cutlass_paged_decode(
    const Word* q, const void* const* table, const Word* k, const Word* v,
    const float* signs, const float* book, Word* out, int count, int length,
    long long stride, float factor, int group) {
#endif
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int h = blockIdx.x / group;
    float query[N], acc[N] = {};
    #pragma unroll
    for (int j = 0; j < N; ++j) query[j] = load(q[blockIdx.x * stride + lane + j * 32]);
    if (PACKED) {
        hadamard(query);
        #pragma unroll
        for (int j = 0; j < N; ++j) query[j] *= signs[lane + j * 32];
    }
    float peak = -__int_as_float(0x7f800000), mass = 0;
    for (int page = 0; page <= count; ++page) {
        bool tail = page == count;
        if (PACKED && tail) {
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                int d = lane + j * 32;
                acc[j] *= signs[d];
                query[j] = load(q[blockIdx.x * stride + d]);
            }
            hadamard(acc);
        }
        const void* const* p = table + page * 2;
        for (int t = warp + blockIdx.y * Warps; t < (tail ? length : Page); t += Warps * gridDim.y) {
            int row = h * Page + t;
            float dot = 0, dense_values[N];
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                int d = lane + j * 32;
                float key;
                if (PACKED && !tail) {
                    key = unpack(p[0], book, gridDim.x / group, h, row, d);
                } else {
                    key = load((tail ? k : (const Word*)p[0])[row * WIDTH + d]);
                    if (!PACKED) dense_values[j] = load((tail ? v : (const Word*)p[1])[row * WIDTH + d]);
                }
                dot += key * query[j];
            }
            #pragma unroll
            for (int delta = 16; delta; delta /= 2)
                dot += __shfl_xor_sync(0xffffffff, dot, delta);
            // Bound live ranges across the packed key, softmax and value stages.
            if (PACKED) __syncwarp();
            float score = dot * factor, next = fmaxf(score, peak);
            float decay = __expf(peak - next), weight = __expf(score - next);
#if BF16
            // A finite weighted average can overflow an unnormalized FP32 sum.
            // Carry each warp's mean separately from its softmax mass.
            float old_mass = mass * decay;
            mass = old_mass + weight;
            decay = old_mass / mass;
            weight /= mass;
#else
            mass = mass * decay + weight;
#endif
            if (PACKED) __syncwarp();
            peak = next;
            #pragma unroll
            for (int j = 0; j < N; ++j) {
                int d = lane + j * 32;
                float value = PACKED && !tail
                    ? unpack(p[1], book, gridDim.x / group, h, row, d)
                    : (PACKED ? load(v[row * WIDTH + d]) : dense_values[j]);
                acc[j] = acc[j] * decay + value * weight;
            }
        }
    }
    __shared__ float parts[Warps][WIDTH], peaks[Warps], masses[Warps];
    if (!lane) {
        peaks[warp] = peak;
        masses[warp] = mass;
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) parts[warp][lane + j * 32] = acc[j];
    __syncthreads();
    if (threadIdx.x >= WIDTH) return;
#ifdef BATCHED
    float* dst = partial + ((b * gridDim.x + blockIdx.x) * Splits + blockIdx.y) * (WIDTH + 2);
    if (!count && blockIdx.y * Warps >= length) {
        dst[threadIdx.x] = 0;
        if (!threadIdx.x) {
            dst[WIDTH] = peak;
            dst[WIDTH + 1] = 0;
        }
        return;
    }
#endif
    float maximum = peaks[0], total = 0, sum = 0;
    #pragma unroll
    for (int w = 1; w < Warps; ++w) maximum = fmaxf(maximum, peaks[w]);
    #pragma unroll
    for (int w = 0; w < Warps; ++w) {
        float scale = __expf(peaks[w] - maximum);
        total += masses[w] * scale;
#if !BF16
        sum += parts[w][threadIdx.x] * scale;
#endif
    }
#if BF16
    #pragma unroll
    for (int w = 0; w < Warps; ++w) {
        float fraction = masses[w] * __expf(peaks[w] - maximum) / total;
        sum += parts[w][threadIdx.x] * fraction;
    }
#else
    sum /= total;
#endif
#ifdef BATCHED
    dst[threadIdx.x] = sum;
    if (!threadIdx.x) {
        dst[WIDTH] = maximum;
        dst[WIDTH + 1] = total;
    }
#else
    out[blockIdx.x * WIDTH + threadIdx.x] = rounded(sum);
#endif
}
