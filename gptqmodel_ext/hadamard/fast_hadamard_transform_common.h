/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <type_traits>

// HIP resolves `std::min` to a `__device__` overload, which cannot be used in a
// constant expression at namespace scope (and makes the kernel traits look like
// host variables). A plain constexpr helper works on both CUDA and HIP, since
// constexpr functions are implicitly __host__ __device__ in CUDA.
constexpr int fht_min(int a, int b) { return a < b ? a : b; }

// The warp shuffles below use __activemask() rather than a hard-coded
// 0xffffffff: HIP requires a 64-bit shuffle mask (a 32-bit literal fails a
// static_assert), while CUDA wants the 32-bit active-lane mask. __activemask()
// is the active-lane set with the right width on both.

////////////////////////////////////////////////////////////////////////////////////////////////////

struct uint8 {
    uint4 u;
    uint4 v;
};

template<int BYTES> struct BytesToType {};

template<>
struct BytesToType<32> {
    using Type = uint8;
    static_assert(sizeof(Type) == 32);
};

template<> struct BytesToType<16> {
    using Type = uint4;
    static_assert(sizeof(Type) == 16);
};

template<> struct BytesToType<8> {
    using Type = uint64_t;
    static_assert(sizeof(Type) == 8);
};

template<> struct BytesToType<4> {
    using Type = uint32_t;
    static_assert(sizeof(Type) == 4);
};

template<> struct BytesToType<2> {
    using Type = uint16_t;
    static_assert(sizeof(Type) == 2);
};

template<> struct BytesToType<1> {
    using Type = uint8_t;
    static_assert(sizeof(Type) == 1);
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct SumOp {
__device__ inline T operator()(T const & x, T const & y) { return x + y; }
};

template<int THREADS>
struct Allreduce {
    static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);
    template<typename T, typename Operator>
    static __device__ inline T run(T x, Operator &op) {
        constexpr int OFFSET = THREADS / 2;
        x = op(x, __shfl_xor_sync(__activemask(), x, OFFSET));
        return Allreduce<OFFSET>::run(x, op);
    }
};

template<>
struct Allreduce<2> {
template<typename T, typename Operator>
static __device__ inline T run(T x, Operator &op) {
    x = op(x, __shfl_xor_sync(__activemask(), x, 1));
    return x;
}
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// https://stackoverflow.com/questions/35311711/whats-the-right-way-to-compute-integral-base-2-logarithms-at-compile-time
constexpr int cilog2(int val) { return val > 0 ? 1 + cilog2(val >> 1) : -1; }

////////////////////////////////////////////////////////////////////////////////////////////////////

template<int kLogN, int kNChunks>
__device__ __forceinline__ void hadamard_mult_thread(float x[kNChunks][1 << kLogN]) {
    constexpr int N = 1 << kLogN;
    #pragma unroll
    for (int i = 0; i < kLogN; ++i) {
        const int stride = 1 << i;
        #pragma unroll
        for (int j = 0; j < N / 2; ++j) {
            const int lo = j & (stride - 1);
            const int idx = (j - lo) * 2 + lo;
            #pragma unroll
            for (int c = 0; c < kNChunks; ++c) {
                const float a = x[c][idx];
                const float b = x[c][idx + stride];
                x[c][idx] = a + b;
                x[c][idx + stride] = a - b;
            }
        }
    }
}

template<int kLogWarpSize, int kStepStart, int kNChunks, int kNItems>
__device__ __forceinline__ void hadamard_mult_warp(float x[kNChunks][kNItems]) {
    constexpr int N = 1 << kLogWarpSize;
    int lane_id = threadIdx.x % N;
    #pragma unroll
    for (int step = kStepStart; step < kLogWarpSize; ++step) {
        const int lane_mask = 1 << step;
        const float sign = (lane_id & lane_mask) ? -1.f : 1.f;
        #pragma unroll
        for (int c = 0; c < kNChunks; ++c) {
            #pragma unroll
            for (int i = 0; i < kNItems; ++i) {
                float x_val_other = __shfl_xor_sync(__activemask(), x[c][i], lane_mask);
                x[c][i] = sign * x[c][i] + x_val_other;
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int kNChunks, int kNElts, typename input_t>
inline __device__ void load_input(input_t *x, float x_vals[kNChunks][kNElts], int dim) {
    using vec_t = typename BytesToType<sizeof(input_t) * kNElts>::Type;
    input_t x_vals_load[kNChunks][kNElts] = {0};
    // Rows are vector-loadable when the row base is aligned to vec_t.  The
    // launcher pads only to that alignment (or not at all when dim is already
    // aligned), so full chunks keep their vector loads and only a partial tail
    // chunk uses element-wise loads.
    const bool vec_ok = (reinterpret_cast<uintptr_t>(x) % alignof(vec_t)) == 0;
    if (vec_ok) {
        #pragma unroll
        for (int c = 0; c < kNChunks; ++c) {
            const int offset = (c * blockDim.x + threadIdx.x) * kNElts;
            if (offset + kNElts <= dim) {
                vec_t loaded = reinterpret_cast<const vec_t*>(x)[c * blockDim.x + threadIdx.x];
                // Copy through vec_t storage instead of aliasing the input_t array.
                memcpy(x_vals_load[c], &loaded, sizeof(vec_t));
            } else if (offset < dim) {
                #pragma unroll
                for (int i = 0; i < kNElts; ++i) {
                    if (offset + i < dim) { x_vals_load[c][i] = x[offset + i]; }
                }
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < kNChunks; ++c) {
            const int offset = (c * blockDim.x + threadIdx.x) * kNElts;
            #pragma unroll
            for (int i = 0; i < kNElts; ++i) {
                if (offset + i < dim) { x_vals_load[c][i] = x[offset + i]; }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < kNChunks; ++c) {
        #pragma unroll
        for (int i = 0; i < kNElts; ++i) { x_vals[c][i] = float(x_vals_load[c][i]); }
    }
}


// Evaluate one Walsh coefficient in butterfly order. The logarithmic
// workspace belongs only to the rare non-finite FP32 coefficient.
template <typename input_t>
__device__ __noinline__ double wide_walsh_coefficient(const input_t *x, int dim, int log_width, int output_col) {
    double partial[16];  // The native entry point supports at most 32768 channels.
    const int width = 1 << log_width;
    for (int col = 0; col < width; ++col) {
        double value = col < dim ? static_cast<double>(static_cast<float>(x[col])) : 0.0;
        if (__popc(static_cast<unsigned>(col & output_col)) & 1) { value = -value; }
        int level = 0;
        for (int prefix = col; (prefix & 1) != 0; prefix >>= 1, ++level) {
            value = partial[level] + value;
        }
        partial[level] = value;
    }
    return partial[log_width];
}

template <int kNChunks, int kNElts, int kWidth, typename output_t>
inline __device__ void store_output(
    output_t *out, const output_t *x, float out_vals[kNChunks][kNElts], int dim, float scale
) {
    using vec_t = typename BytesToType<sizeof(output_t) * kNElts>::Type;
    output_t out_vals_store[kNChunks][kNElts];
    // Standard Walsh kernels have a power-of-two width. FP16 sums
    // fit FP32 even at the largest supported dimension.
    bool needs_wide = false;
    if constexpr ((kWidth & (kWidth - 1)) == 0 && !std::is_same_v<output_t, c10::Half>) {
        #pragma unroll
        for (int c = 0; c < kNChunks; ++c) {
            #pragma unroll
            for (int i = 0; i < kNElts; ++i) { needs_wide |= !isfinite(out_vals[c][i]); }
        }
    }
    if (needs_wide) {
        #pragma unroll
        for (int c = 0; c < kNChunks; ++c) {
            #pragma unroll
            for (int i = 0; i < kNElts; ++i) {
                const float coefficient = out_vals[c][i];
                const int col = (c * blockDim.x + threadIdx.x) * kNElts + i;
                float value = coefficient * scale;
                if (!isfinite(coefficient) && col < dim) {
                    value = static_cast<float>(wide_walsh_coefficient(x, dim, cilog2(kWidth), col) * scale);
                }
                out_vals_store[c][i] = value;
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < kNChunks; ++c) {
            #pragma unroll
            for (int i = 0; i < kNElts; ++i) { out_vals_store[c][i] = out_vals[c][i] * scale; }
        }
    }
    const bool vec_ok = (reinterpret_cast<uintptr_t>(out) % alignof(vec_t)) == 0;
    if (vec_ok) {
        #pragma unroll
        for (int c = 0; c < kNChunks; ++c) {
            const int offset = (c * blockDim.x + threadIdx.x) * kNElts;
            if (offset + kNElts <= dim) {
                vec_t stored;
                // Copy through vec_t storage instead of aliasing the output_t array.
                memcpy(&stored, out_vals_store[c], sizeof(vec_t));
                reinterpret_cast<vec_t*>(out)[c * blockDim.x + threadIdx.x] = stored;
            } else if (offset < dim) {
                #pragma unroll
                for (int i = 0; i < kNElts; ++i) {
                    if (offset + i < dim) { out[offset + i] = out_vals_store[c][i]; }
                }
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < kNChunks; ++c) {
            const int offset = (c * blockDim.x + threadIdx.x) * kNElts;
            #pragma unroll
            for (int i = 0; i < kNElts; ++i) {
                if (offset + i < dim) { out[offset + i] = out_vals_store[c][i]; }
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Permute the thread slot within a kNWarps-wide transpose so that both the
// 16-byte path (groups of eight lanes) and the 8-byte half/bfloat16 path
// (groups of sixteen lanes) hit distinct bank groups on the row and transposed
// column accesses.  The map is an invertible linear transform on bits 0..3
// with bits 4..7 preserved, so it is a bijection on [0, kNThreads).
__device__ __forceinline__ int hadamard_exchange_smem_index(int index) {
    int swizzled = index ^ ((index >> 5) & 3);
    swizzled ^= ((index ^ (index >> 7)) & 1) << 2;
    swizzled ^= ((index ^ (index >> 1)) & 1) << 3;
    return swizzled;
}

// Pre=true means the exchange before the hadamard_mult_warp, Pre=false means after.
template <int kNChunks, int kChunksPerExchange, int kNElts, int kWarpSize, int kNWarps, bool Pre, typename vec_t>
inline __device__ void exchange_smem_pre(float x_vals[kNChunks][kNElts], vec_t *smem) {
    constexpr int kNThreads = kWarpSize * kNWarps;
    constexpr int kNExchangePerVec = kNElts / (sizeof(vec_t) / sizeof(float));
    const int warp_id = threadIdx.x / kWarpSize;
    const int lane_id = threadIdx.x % kWarpSize;
    const int row_t = threadIdx.x % kNWarps;
    const int col_t = threadIdx.x / kNWarps;
    const int write_index = hadamard_exchange_smem_index(warp_id * kWarpSize + lane_id);
    const int read_index = hadamard_exchange_smem_index(row_t * kWarpSize + col_t);
    // Write and read the transposed slot through the same swizzle so the
    // transpose is exact and both phases are bank-conflict free. Copy through
    // vec_t storage instead of aliasing the float array, which would violate
    // strict aliasing.
    #pragma unroll
    for (int c0 = 0; c0 < kNChunks / kChunksPerExchange; ++c0) {
        __syncthreads();
        #pragma unroll
        for (int c1 = 0; c1 < kChunksPerExchange; ++c1) {
            vec_t packed[kNExchangePerVec];
            memcpy(packed, x_vals[c0 * kChunksPerExchange + c1], sizeof(packed));
            #pragma unroll
            for (int r = 0; r < kNExchangePerVec; ++r) {
                smem[(c1 * kNExchangePerVec + r) * kNThreads + (Pre ? write_index : read_index)] = packed[r];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int c1 = 0; c1 < kChunksPerExchange; ++c1) {
            vec_t packed[kNExchangePerVec];
            #pragma unroll
            for (int r = 0; r < kNExchangePerVec; ++r) {
                packed[r] = smem[(c1 * kNExchangePerVec + r) * kNThreads + (Pre ? read_index : write_index)];
            }
            memcpy(x_vals[c0 * kChunksPerExchange + c1], packed, sizeof(packed));
        }
    }
}
