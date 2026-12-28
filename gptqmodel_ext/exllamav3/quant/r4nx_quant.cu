// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
//
// Native R4NX tile encoder for CUDA (SM80+) and ROCm (RDNA4 gfx1200/gfx1201).
//
// This is the device version of encode_r4nx_states in
// gptqmodel/exllamav3/r4nx.py, which stays the oracle and the fallback for
// hosts without the extension. The search is the same Viterbi over the packed
// bitstream: each step appends a kv-bit field to the 32 - 2 * kv bit overlap
// prefix, the four weights of the step are decoded from the resulting
// 32 - kv bit state, and every successor prefix keeps its cheapest incoming
// path. 3.5 and 4.0 bpw keep every prefix (16 and 1); 2.5 and 3.0 bpw keep the
// `beam` cheapest prefixes, like the Q4NX kernel this is modelled on.
//
// The numerics match the torch reference on the same device bit for bit:
//
//   * targets are input * fp32(1 / alpha). torch evaluates a tensor divided by
//     a CPU scalar on CUDA/ROCm as a multiply by the reciprocal, so this is
//     what the reference sees on the GPU (the CPU reference divides).
//   * a candidate's cost is ((((prior + d0^2) + d1^2) + d2^2) + d3^2) with
//     every operation rounded separately, as torch's eager elementwise ops do.
//     Contraction into FMA is disabled explicitly on both toolchains.
//   * keys are (cost bits, state) compared as one 64-bit integer, so equal
//     costs are broken by the smallest state, as in the reference.
//
// The exhaustive rates therefore return the reference's suffixes exactly. The
// beam rates select the same set of prefixes per step as the reference too;
// the only order-dependent step, the beam's slot order, never feeds a
// comparison.

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

#include "r4nx.cuh"

// HIP's *_sync warp builtins require a 64-bit mask (the wave32 adjustment
// keeps the low half); CUDA's take a 32-bit one.
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
#define R4NX_WARP_MASK 0xffffffffffffffffull
#else
#define R4NX_WARP_MASK 0xffffffffu
#endif

namespace {

using Key = unsigned long long;
constexpr int tile_weights = 256;
constexpr int steps = 64;
constexpr int threads = 256;
constexpr int slot_bits = 7;  // Up to 128 live beam prefixes.
constexpr uint32_t slot_mask = (1u << slot_bits) - 1u;
constexpr Key empty_key = ~Key{0};
// fp32(1 / alpha), the reciprocal torch multiplies by for ``tiles / alpha``.
constexpr float inverse_alpha = 1.0f / EXL3_R4NX_ALPHA;

// Signed byte ``c`` of the decode product as an exact float. CUDA XORs the
// product with 0x80808080, which maps each signed byte s to the unsigned byte
// s + 128, places that byte in the low mantissa of 2^23 with one PRMT (the 0x4b
// exponent byte comes from the second operand) and removes 2^23 + 128 with one
// exact FADD, avoiding the quarter-rate I2F. RDNA sign-extends the byte with
// one v_bfe_i32 and converts it with the full-rate v_cvt_f32_i32.
template <int c>
__device__ __forceinline__ float signed_level(uint32_t product)
{
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    return float(int(int8_t(uint8_t(product >> (8 * c)))));
#else
    return __int_as_float(__byte_perm(product ^ 0x80808080u, 0x4b000000u, 0x7440u | c)) - 8388736.0f;
#endif
}

// total + diff * diff with both operations rounded, never fused: the torch
// reference squares and adds in separate elementwise kernels.
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
__device__ __forceinline__ float add_square(float total, float diff)
{
    #pragma clang fp contract(off)
    return total + diff * diff;
}
#else
__device__ __forceinline__ float add_square(float total, float diff)
{
    return __fadd_rn(total, __fmul_rn(diff, diff));
}
#endif

__device__ __forceinline__ Key key_min(Key a, Key b)
{
    return b < a ? b : a;
}

// Key of one candidate from its decode product and its ``path`` word
// (state << slot_bits | predecessor slot). The key orders (cost, state); the
// predecessor slot below the state is only for the backtrack, because the
// state already identifies the predecessor's prefix. Callers step the product
// by a constant (``(state + k) * M = state * M + k * M`` mod 2^32), so the
// inner loops need no multiply (v_mul_lo_u32 is quarter rate on RDNA).
__device__ __forceinline__ Key candidate_key(uint32_t product, uint32_t path, float prior, float4 target)
{
    float cost = add_square(prior, signed_level<0>(product) - target.x);
    cost = add_square(cost, signed_level<1>(product) - target.y);
    cost = add_square(cost, signed_level<2>(product) - target.z);
    cost = add_square(cost, signed_level<3>(product) - target.w);
    return (Key{__float_as_uint(cost)} << 32) | path;
}

// Minimum, AND and OR over aligned groups of ``width`` lanes (a power of two
// <= 16, so the group stays inside a wave32 or wave64 wavefront and inside a
// CUDA warp).
template <int width>
__device__ __forceinline__ Key lane_min(Key key)
{
    #pragma unroll
    for (int offset = width / 2; offset > 0; offset /= 2)
        key = key_min(key, __shfl_xor_sync(R4NX_WARP_MASK, key, offset, width));
    return key;
}

template <int width>
__device__ __forceinline__ void lane_and_or(Key& all, Key& any)
{
    #pragma unroll
    for (int offset = width / 2; offset > 0; offset /= 2)
    {
        all &= __shfl_xor_sync(R4NX_WARP_MASK, all, offset, width);
        any |= __shfl_xor_sync(R4NX_WARP_MASK, any, offset, width);
    }
}

// The beam-th smallest of the block's candidate keys (each thread holds
// ``count`` of them in registers; empty_key marks an unreached successor), by
// a byte-wise radix select. Keys are unique, so exactly ``beam`` candidates are
// <= the result.
//
// The leading bytes every candidate shares (the cost's sign and exponent, in
// practice) are found with one AND/OR reduction and skipped, and the bucket
// holding the beam-th key is found by a parallel prefix sum over the 256
// buckets rather than a serial scan in one thread.
template <int count, int beam>
__device__ Key beam_cutoff(const Key (&keys)[count])
{
    constexpr int groups = threads / 16;
    __shared__ unsigned histogram[256];
    __shared__ unsigned group_total[groups];
    __shared__ Key group_all[groups], group_any[groups];
    __shared__ Key found_prefix;
    __shared__ unsigned found_rank;
    __shared__ bool found_done;

    Key all = empty_key, any = 0;
    #pragma unroll
    for (int i = 0; i < count; ++i)
    {
        if (keys[i] != empty_key)
        {
            all &= keys[i];
            any |= keys[i];
        }
    }
    lane_and_or<16>(all, any);
    if (threadIdx.x % 16 == 0)
    {
        group_all[threadIdx.x / 16] = all;
        group_any[threadIdx.x / 16] = any;
    }
    histogram[threadIdx.x] = 0;
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < groups; ++g)
    {
        all &= group_all[g];
        any |= group_any[g];
    }
    const Key differ = all ^ any;
    int shift = 56;
    while (shift > 0 && ((differ >> shift) & 255) == 0)
        shift -= 8;
    Key mask = shift == 56 ? 0 : ~((Key{1} << (shift + 8)) - 1);
    Key prefix = all & mask;
    unsigned rank = beam;

    for (;; shift -= 8)
    {
        #pragma unroll
        for (int i = 0; i < count; ++i)
        {
            const Key key = keys[i];
            if (key != empty_key && (key & mask) == prefix)
                atomicAdd(&histogram[(key >> shift) & 255], 1u);
        }
        __syncthreads();

        // Inclusive prefix sum over the buckets: shuffles inside groups of 16
        // buckets, then the group totals.
        const unsigned size = histogram[threadIdx.x];
        unsigned inclusive = size;
        #pragma unroll
        for (int offset = 1; offset < 16; offset *= 2)
        {
            const unsigned other = __shfl_up_sync(R4NX_WARP_MASK, inclusive, offset, 16);
            if (threadIdx.x % 16 >= offset)
                inclusive += other;
        }
        if (threadIdx.x % 16 == 15)
            group_total[threadIdx.x / 16] = inclusive;
        histogram[threadIdx.x] = 0;  // Ready for the next pass.
        __syncthreads();
        for (int g = 0; g < int(threadIdx.x / 16); ++g)
            inclusive += group_total[g];
        const unsigned exclusive = inclusive - size;
        // Exactly one bucket holds the rank-th key.
        if (exclusive < rank && rank <= inclusive)
        {
            found_rank = rank - exclusive;
            found_prefix = prefix | (Key{threadIdx.x} << shift);
            found_done = rank - exclusive == size;
        }
        __syncthreads();
        rank = found_rank;
        prefix = found_prefix;
        mask |= Key{255} << shift;
        if (found_done || shift == 0)
            break;
    }
    return prefix | ~mask;
}

template <int KV, int beam>
__global__ void __launch_bounds__(threads) cutlass_quantize_kernel(
    const float* input, float* output, int16_t* suffixes, uint32_t* history)
{
    constexpr int class_count = 1 << (32 - 2 * KV);
    constexpr int suffix_count = 1 << KV;
    constexpr bool exact = beam == class_count;
    // Successor keys each thread holds in registers for the beam selection.
    constexpr int held = exact ? 1 : class_count / threads;
    constexpr uint32_t multiplier = EXL3_R4NX_MULTIPLIER;
    static_assert(beam <= class_count && beam <= (1 << slot_bits));
    static_assert((32 - KV) + slot_bits <= 32, "state and slot must share the key's low word");

    // 16-byte aligned so each step's four targets load as one 128-bit read.
    __shared__ __align__(16) float targets[tile_weights];
    __shared__ Key candidates[exact ? class_count : 1];
    __shared__ Key partial[KV == 16 ? threads / 16 : 1];
    __shared__ float costs[beam];
    __shared__ int classes[beam];
    __shared__ uint32_t path_states[steps];
    __shared__ unsigned taken;

    const size_t tile_offset = size_t{blockIdx.x} * tile_weights;
    history += size_t{blockIdx.x} * steps * beam;
    targets[threadIdx.x] = input[tile_offset + threadIdx.x] * inverse_alpha;
    if (threadIdx.x == 0)
    {
        costs[0] = 0.f;
        classes[0] = 0;  // The prefix preceding the tile is zero.
    }
    __syncthreads();

    for (int step = 0; step < steps; ++step)
    {
        const float4 target = *reinterpret_cast<const float4*>(targets + 4 * step);
        const int live = step == 0 ? 1 : beam;
        Key best[held];
        #pragma unroll
        for (int i = 0; i < held; ++i)
            best[i] = empty_key;
        if constexpr (!exact)
        {
            if (threadIdx.x == 0)
                taken = 0;
        }

        if constexpr (KV == 16)
        {
            // 4.0 bpw: the state is the field and there is one (empty) prefix,
            // so every step picks the best of the 65536 fields. Fields ascend
            // by ``threads`` per iteration.
            static_assert(class_count == 1 && beam == 1);
            const float prior = costs[0];
            Key lane_best[4] = {empty_key, empty_key, empty_key, empty_key};
            uint32_t product = threadIdx.x * multiplier;
            uint32_t path = threadIdx.x << slot_bits;
            #pragma unroll 4
            for (int j = 0; j < suffix_count / threads; ++j)
            {
                lane_best[j & 3] = key_min(lane_best[j & 3], candidate_key(product, path, prior, target));
                product += threads * multiplier;
                path += threads << slot_bits;
            }
            const Key reduced = lane_min<16>(
                key_min(key_min(lane_best[0], lane_best[1]), key_min(lane_best[2], lane_best[3])));
            if (threadIdx.x % 16 == 0)
                partial[threadIdx.x / 16] = reduced;
            __syncthreads();
            if (threadIdx.x == 0)
            {
                Key best_key = partial[0];
                #pragma unroll
                for (int i = 1; i < threads / 16; ++i)
                    best_key = key_min(best_key, partial[i]);
                candidates[0] = best_key;
            }
        }
        else if constexpr (KV == 14)
        {
            // 3.5 bpw keeps all 16 prefixes. The successor prefix is the low
            // four field bits; sixteen lanes share each successor and reduce
            // it with shuffles. Slots are indexed directly by prefix.
            constexpr int lanes = 16;
            constexpr int stride = lanes * class_count;
            static_assert(exact && class_count * lanes == threads);
            const int successor = threadIdx.x / lanes;
            const int lane = threadIdx.x % lanes;
            Key lane_best[2] = {empty_key, empty_key};
            for (int previous = 0; previous < live; ++previous)
            {
                const float prior = costs[previous];
                const uint32_t state = (uint32_t(previous) << KV) | uint32_t(lane * class_count + successor);
                uint32_t product = state * multiplier;
                uint32_t path = (state << slot_bits) | uint32_t(previous);
                #pragma unroll 4
                for (int j = 0; j < suffix_count / stride; ++j)
                {
                    lane_best[j & 1] = key_min(lane_best[j & 1], candidate_key(product, path, prior, target));
                    product += stride * multiplier;
                    path += stride << slot_bits;
                }
            }
            const Key reduced = lane_min<lanes>(key_min(lane_best[0], lane_best[1]));
            if (lane == 0)
                candidates[successor] = reduced;
        }
        else if constexpr (KV == 12)
        {
            // 3.0 bpw: the successor prefix is the low eight field bits. Each
            // thread owns one successor and covers its sixteen fields for every
            // live predecessor.
            static_assert(class_count == threads && held == 1);
            constexpr int fields_per_thread = suffix_count / threads;
            Key lane_best[4] = {empty_key, empty_key, empty_key, empty_key};
            for (int previous = 0; previous < live; ++previous)
            {
                const float prior = costs[previous];
                const uint32_t state = (uint32_t(classes[previous]) << KV) | threadIdx.x;
                const uint32_t product = state * multiplier;
                const uint32_t path = (state << slot_bits) | uint32_t(previous);
                #pragma unroll
                for (int j = 0; j < fields_per_thread; ++j)
                    lane_best[j & 3] = key_min(lane_best[j & 3], candidate_key(
                        product + j * threads * multiplier, path + (j * threads << slot_bits), prior, target));
            }
            best[0] = key_min(key_min(lane_best[0], lane_best[1]), key_min(lane_best[2], lane_best[3]));
        }
        else
        {
            // 2.5 bpw: the successor prefix is (predecessor & 3) << 10 | field.
            // The thread owns the low eight field bits; the field's top two
            // bits and the predecessor's low two bits pick one of sixteen
            // registers, so register i holds successor i * 256 + thread. The
            // switch is uniform across the block for each predecessor.
            static_assert(KV == 10 && suffix_count == 4 * threads && held == 16);
            for (int previous = 0; previous < live; ++previous)
            {
                const int previous_class = classes[previous];
                const float prior = costs[previous];
                const uint32_t state = (uint32_t(previous_class) << KV) | threadIdx.x;
                const uint32_t product = state * multiplier;
                const uint32_t path = (state << slot_bits) | uint32_t(previous);
                Key key[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    key[k] = candidate_key(
                        product + k * threads * multiplier, path + (k * threads << slot_bits), prior, target);
                switch (previous_class & 3)
                {
                    case 0:
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) best[k] = key_min(best[k], key[k]);
                        break;
                    case 1:
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) best[4 + k] = key_min(best[4 + k], key[k]);
                        break;
                    case 2:
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) best[8 + k] = key_min(best[8 + k], key[k]);
                        break;
                    default:
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) best[12 + k] = key_min(best[12 + k], key[k]);
                        break;
                }
            }
        }

        if constexpr (exact)
        {
            // Every successor survives, in the slot named by its prefix.
            __syncthreads();
            if (threadIdx.x < class_count)
            {
                const Key key = candidates[threadIdx.x];
                history[step * beam + threadIdx.x] = uint32_t(key);
                costs[threadIdx.x] = __uint_as_float(uint32_t(key >> 32));
            }
        }
        else
        {
            // Keep the beam cheapest successors. The first step reaches at
            // least ``beam`` successors at 2.5 and 3.0 bpw. beam_cutoff's
            // barriers also order this step's reads of costs/classes before
            // the writes below.
            const Key cutoff = beam_cutoff<held, beam>(best);
            #pragma unroll
            for (int i = 0; i < held; ++i)
            {
                const Key key = best[i];
                if (key == empty_key || key > cutoff)
                    continue;
                const unsigned slot = atomicAdd(&taken, 1u);
                history[step * beam + slot] = uint32_t(key);
                costs[slot] = __uint_as_float(uint32_t(key >> 32));
                classes[slot] = i * threads + threadIdx.x;
            }
        }
        __syncthreads();
    }

    // Backtrack from the cheapest final path, ties to the smallest state.
    if (threadIdx.x == 0)
    {
        int best_slot = 0;
        Key best = empty_key;
        for (int slot = 0; slot < beam; ++slot)
        {
            const uint32_t state = history[(steps - 1) * beam + slot] >> slot_bits;
            const Key key = (Key{__float_as_uint(costs[slot])} << 32) | state;
            if (key < best)
            {
                best = key;
                best_slot = slot;
            }
        }
        for (int step = steps - 1; step >= 0; --step)
        {
            const uint32_t path = history[step * beam + best_slot];
            path_states[step] = path >> slot_bits;
            best_slot = path & slot_mask;
        }
    }
    __syncthreads();

    // Decode the chosen path: thread t writes weight t (step t / 4, byte t % 4).
    const uint32_t state = path_states[threadIdx.x / 4];
    const int byte = threadIdx.x % 4;
    const int level = int(int8_t(uint8_t(r4nx_product(state) >> (8 * byte))));
    output[tile_offset + threadIdx.x] = float(level) * EXL3_R4NX_ALPHA;
    suffixes[tile_offset + threadIdx.x] = threadIdx.x < steps
        ? int16_t(uint16_t(path_states[threadIdx.x] & (suffix_count - 1)))
        : int16_t(0);
}

template <int KV, int beam>
void launch(const float* in, float* out, int16_t* codes, uint32_t* back, int64_t tiles, cudaStream_t stream)
{
    cutlass_quantize_kernel<KV, beam><<<static_cast<unsigned>(tiles), threads, 0, stream>>>(in, out, codes, back);
}

void quantize_tiles(const at::Tensor& input, at::Tensor& output, at::Tensor& suffixes, int64_t kv, bool scale_search)
{
    TORCH_CHECK(r4nx_supports_step_bits(kv), "R4NX requires 2.5, 3.0, 3.5, or 4.0 bpw (kv in {10, 12, 14, 16})");
    TORCH_CHECK(input.dim() == 2 && input.size(1) == tile_weights
        && output.sizes() == input.sizes() && suffixes.sizes() == input.sizes(),
        "R4NX quantization expects matching [tiles, 256] buffers");
    TORCH_CHECK(input.scalar_type() == at::kFloat && output.scalar_type() == at::kFloat
        && suffixes.scalar_type() == at::kShort, "R4NX quantization expects FP32 input/output and int16 suffixes");
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous() && suffixes.is_contiguous()
        && input.device() == output.device() && input.device() == suffixes.device(),
        "R4NX quantization expects contiguous buffers on one device");
    TORCH_CHECK(input.is_cuda(), "R4NX native quantization expects GPU tensors");
    const int64_t tiles = input.size(0);
    if (!tiles)
        return;
    TORCH_CHECK(tiles <= std::numeric_limits<int>::max(), "Too many R4NX tiles");

    // Beam per rate: the reference's default (128 at 2.5/3.0 bpw, every prefix
    // at 3.5/4.0 bpw) and the scale search's narrower 32-prefix beam.
    int beam = 1;
    if (kv == 14)
        beam = 16;
    else if (kv <= 12)
        beam = scale_search ? 32 : 128;

    const c10::cuda::CUDAGuard guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto history = at::empty({tiles, steps, beam}, input.options().dtype(at::kInt));
    const float* in = input.const_data_ptr<float>();
    float* out = output.data_ptr<float>();
    auto* codes = suffixes.data_ptr<int16_t>();
    auto* back = reinterpret_cast<uint32_t*>(history.data_ptr<int32_t>());
    if (kv == 10 && scale_search)
        launch<10, 32>(in, out, codes, back, tiles, stream);
    else if (kv == 10)
        launch<10, 128>(in, out, codes, back, tiles, stream);
    else if (kv == 12 && scale_search)
        launch<12, 32>(in, out, codes, back, tiles, stream);
    else if (kv == 12)
        launch<12, 128>(in, out, codes, back, tiles, stream);
    else if (kv == 14)
        launch<14, 16>(in, out, codes, back, tiles, stream);
    else
        launch<16, 1>(in, out, codes, back, tiles, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(gptqmodel_exllamav3, m)
{
    m.def("quantize_tiles_r4nx(Tensor input, Tensor(a!) output, Tensor(b!) suffixes, int kv, bool scale_search) -> ()");
}

TORCH_LIBRARY_IMPL(gptqmodel_exllamav3, CUDA, m)
{
    m.impl("quantize_tiles_r4nx", &quantize_tiles);
}
