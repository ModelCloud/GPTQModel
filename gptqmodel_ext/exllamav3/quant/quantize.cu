#include <cuda_fp16.h>
#include "quantize.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include "../util.h"
#include "../util.cuh"
#include "codebook.cuh"
#include "exl3_devctx.cuh"
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

#define NUM_THREADS 1024
#define H_INF __ushort_as_half(0x7c00)
#define H_NINF __ushort_as_half(0xfc00)
// fp32 +inf for the trellis inner-loop arithmetic on ROCm/HIP and pre-Ampere CUDA,
// or when exact FP32 cost accumulation is selected.
#define H_INF_F __int_as_float(0x7f800000)

// Native SM80+ CUDA half2 cost accumulation mode:
//   0 = FP32 cost accumulation for all K (100% bit-exact with FP32 oracle)
//   1 = SM80+ CUDA native half2 cost accumulation for all K (ROCm/HIP always uses FP32)
//   2 = SM80+ CUDA native half2 for K <= 6, FP32 for K >= 7 (ROCm/HIP always uses FP32)
#ifndef EXL3_VITERBI_FP16_COST
#define EXL3_VITERBI_FP16_COST 1
#endif

namespace
{

__host__ __device__ constexpr int quantize_edge_row_bytes(int K)
{
    const int edges = 65536 >> K;
    return (K <= 4) ? (edges >> 1) : edges;
}

template <int K>
__device__ __host__ constexpr bool use_fp16_cost_acc()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
    #if EXL3_VITERBI_FP16_COST == 1
        return true;
    #elif EXL3_VITERBI_FP16_COST == 2
        return (K <= 6);
    #else
        return false;
    #endif
#else
    return false;
#endif
}

template <int cb>
__device__ __forceinline__ constexpr uint32_t cb_mult()
{
    if constexpr (cb == 0) return 89226354u;
    else if constexpr (cb == 1) return 0xCBAC1FEDu;
    else return 0x83DCD12Du;
}

template <int cb>
__device__ __forceinline__ constexpr uint32_t cb_add()
{
    if constexpr (cb == 0) return 64248484u;
    else return 0u;
}

// Fast 2-state decode from pre-multiplied linear hash states x0, x1
// (bit-exact with decode_3inst<cb>(state) for all 65,536 states).
template <int cb>
__device__ __forceinline__ half2 decode_premul_pair(uint32_t x0, uint32_t x1)
{
    if constexpr (cb == 0 || cb == 1)
    {
        x0 = exl3_lop3_6a(x0, 0x8fff8fffu, 0x3b603b60u);
        x1 = exl3_lop3_6a(x1, 0x8fff8fffu, 0x3b603b60u);
        half2_uint32 xu0(x0);
        half2_uint32 xu1(x1);
        half2 d0 = __lows2half2(xu0.as_half2, xu1.as_half2);
        half2 d1 = __highs2half2(xu0.as_half2, xu1.as_half2);
        return __hadd2(d0, d1);
    }
    else
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
        uint32_t sum0, sum1;
        asm("dp4a.u32.u32 %0, %1, 0x01010101, 0x6400;" : "=r"(sum0) : "r"(x0));
        asm("dp4a.u32.u32 %0, %1, 0x01010101, 0x6400;" : "=r"(sum1) : "r"(x1));
        half2 h2 = half2_uint32(__byte_perm(sum0, sum1, 0x5410u)).as_half2;
#else
        const uint32_t acc = 0x6400u;
        const uint32_t sum0 = exl3_vabsdiff4_sum(x0, acc);
        const uint32_t sum1 = exl3_vabsdiff4_sum(x1, acc);
        half_uint16 h0((uint16_t) sum0);
        half_uint16 h1((uint16_t) sum1);
        half2 h2 = __halves2half2(h0.as_half, h1.as_half);
#endif
        const half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eee));
        const half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931));
        return __hfma2(h2, k_inv_h2, k_bias_h2);
    }
}

__device__ __forceinline__ float2 exl3_half2_to_float2(half2 h)
{
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    return make_float2(__half2float(__low2half(h)), __half2float(__high2half(h)));
#else
    return __half22float2(h);
#endif
}

__device__ __forceinline__ uint32_t exl3_lop3_sel(uint32_t a, uint32_t b, uint32_t mask)
{
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xca;" : "=r"(d) : "r"(mask), "r"(a), "r"(b));
    return d;
#else
    return (a & mask) | (b & ~mask);
#endif
}

__device__ __forceinline__ uint32_t bitrev5(uint32_t x)
{
    return __brev(x) >> 27;
}

// Tie-break key matching the exact 1024-thread warp+block shuffle reduction order.
__device__ __forceinline__ uint32_t argmin_tie_key(int e)
{
    uint32_t u = (uint32_t) e;
    uint32_t w = (u >> 5) & 31u;
    uint32_t l = u & 31u;
    return (bitrev5(w) << 11) | (bitrev5(l) << 6) | (u >> 10);
}

struct QuantizeLaunchCache
{
    static constexpr int kNumAttrSlots = 27; // 24 standard (K=1..8, cb=0..2) + 3 compact (K=2, cb=0..2)

    std::mutex mtx;
    std::atomic<int> max_shmem[MAX_DEVICES];
    std::atomic<bool> attr_set[MAX_DEVICES][kNumAttrSlots];

    QuantizeLaunchCache()
    {
        for (int d = 0; d < MAX_DEVICES; ++d)
        {
            max_shmem[d].store(0, std::memory_order_relaxed);
            for (int s = 0; s < kNumAttrSlots; ++s)
                attr_set[d][s].store(false, std::memory_order_relaxed);
        }
    }

    int get_max_shmem(int device)
    {
        const bool cacheable = (device >= 0 && device < MAX_DEVICES);
        if (cacheable)
        {
            const int cached = max_shmem[device].load(std::memory_order_acquire);
            if (cached > 0) return cached;
        }
        std::lock_guard<std::mutex> lock(mtx);
        if (cacheable)
        {
            const int cached = max_shmem[device].load(std::memory_order_relaxed);
            if (cached > 0) return cached;
        }
        int val = 0;
        cudaError_t err = cudaSuccess;
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
        cudaDeviceProp device_props;
        err = cudaGetDeviceProperties(&device_props, device);
        if (err == cudaSuccess)
            val = (int) device_props.sharedMemPerBlockOptin;
#else
        err = cudaDeviceGetAttribute(
            &val,
            cudaDevAttrMaxSharedMemoryPerBlockOptin,
            device
        );
#endif
        if (err != cudaSuccess)
        {
            (void) cudaGetLastError();
            TORCH_CHECK(
                false,
                "EXL3 quantize_tiles failed to query shared-memory limit on device ",
                device, ": ", cudaGetErrorString(err)
            );
        }
        if (cacheable && val > 0)
            max_shmem[device].store(val, std::memory_order_release);
        return val;
    }

    void ensure_dynamic_shmem(int device, int slot, const void* func, int shmem, int max_shmem)
    {
        // Only opt in to extended dynamic shared memory when needed (> 48 KiB);
        // calling cudaFuncSetAttribute with small shmem on SM120 shrinks the
        // SMEM carveout and can cap active CTAs/SM.
        if (shmem <= 49152) return;
        const bool cacheable = (device >= 0 && device < MAX_DEVICES && slot >= 0 && slot < kNumAttrSlots);
        if (cacheable && attr_set[device][slot].load(std::memory_order_acquire))
            return;
        std::lock_guard<std::mutex> lock(mtx);
        if (cacheable && attr_set[device][slot].load(std::memory_order_relaxed))
            return;
        // Static LDS counts against the same per-block opt-in limit as the
        // dynamic request. Catch a future kernel that adds static LDS (for
        // example, HIP's __syncthreads_or lowering) before the attribute call
        // fails with an opaque runtime error.
        cudaFuncAttributes attrs{};
        cudaError_t attr_err = cudaFuncGetAttributes(&attrs, func);
        if (attr_err != cudaSuccess)
        {
            (void) cudaGetLastError();
            TORCH_CHECK(
                false,
                "EXL3 quantize_tiles cudaFuncGetAttributes failed on device ",
                device, ": ", cudaGetErrorString(attr_err)
            );
        }
        TORCH_CHECK(
            (size_t) attrs.sharedSizeBytes + (size_t) shmem <= (size_t) max_shmem,
            "EXL3 quantize_tiles needs ", shmem, " B of dynamic shared memory plus ",
            attrs.sharedSizeBytes, " B of static shared memory, but this device allows at most ",
            max_shmem, " B per block. Use bits >= 3 for this codebook on this GPU."
        );
        cudaError_t err = cudaFuncSetAttribute(
            func,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shmem
        );
        if (err != cudaSuccess)
        {
            (void) cudaGetLastError();
            TORCH_CHECK(
                false,
                "EXL3 quantize_tiles cudaFuncSetAttribute(MaxDynamicSharedMemorySize=",
                shmem, ") failed on device ", device, ": ", cudaGetErrorString(err)
            );
        }
        if (cacheable)
            attr_set[device][slot].store(true, std::memory_order_release);
    }
};

QuantizeLaunchCache& quantize_launch_cache()
{
    static QuantizeLaunchCache cache;
    return cache;
}

enum : int
{
    EXL3_STATUS_NONFINITE = 1,
    EXL3_STATUS_SATURATED = 2,
};

// Per-(device, stream) 4-byte device status flag + host launch-pair mutex.
// Every quantize_tiles call serializes its host-side [fast, rescaled] enqueue
// pair on entry->launch_mtx so concurrent threads sharing the same CUDA stream
// never interleave across *d_flag, while distinct streams use distinct mutexes
// (zero cross-stream contention). On normal batches the 1-CTA async fallback
// reads *d_flag == 0 and exits immediately (~1.5 us, zero host sync); on
// saturated/non-finite batches it resolves saturated tiles and resets
// *d_flag = 0 on-device before returning.
struct StreamStatusCache
{
    struct Entry
    {
        std::mutex launch_mtx;
        at::Tensor flag_tensor;
        int* d_flag = nullptr;
    };

    std::mutex mtx;
    std::unordered_map<uint64_t, std::unique_ptr<Entry>> entries[MAX_DEVICES];

    Entry* get_entry(int device, c10::cuda::CUDAStream cuda_stream)
    {
        const cudaStream_t stream = cuda_stream.stream();
        const uint64_t key = (uint64_t) (uintptr_t) stream;
        thread_local int tls_device = -1;
        thread_local uint64_t tls_key = 0;
        thread_local Entry* tls_entry = nullptr;
        if (tls_entry != nullptr && tls_device == device && tls_key == key)
            return tls_entry;

        TORCH_CHECK(
            device >= 0 && device < MAX_DEVICES,
            "EXL3 quantize_tiles device ordinal ", device, " exceeds MAX_DEVICES=", MAX_DEVICES
        );
        std::lock_guard<std::mutex> lock(mtx);
        auto& table = entries[device];
        auto it = table.find(key);
        if (it != table.end())
        {
            Entry* entry = it->second.get();
            tls_device = device;
            tls_key = key;
            tls_entry = entry;
            return entry;
        }
        // Allocate the 4-byte status flag through PyTorch's caching allocator on
        // this exact (device, stream) so zero-free-VRAM states reuse or trigger
        // PyTorch's cached-block reclaim instead of dying in raw cudaMalloc().
        c10::cuda::CUDAStreamGuard stream_guard(cuda_stream);
        at::Tensor flag_tensor = at::empty(
            {1},
            at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device)
        );
        int* d_flag = flag_tensor.data_ptr<int>();
        TORCH_CHECK(d_flag != nullptr, "EXL3 quantize_tiles allocated null status_flag tensor");
        cudaError_t err = cudaMemsetAsync(d_flag, 0, sizeof(int), stream);
        if (err != cudaSuccess)
        {
            (void) cudaGetLastError();
            TORCH_CHECK(false, "EXL3 quantize_tiles cudaMemsetAsync(status_flag) failed: ", cudaGetErrorString(err));
        }
        auto owned = std::make_unique<Entry>();
        owned->flag_tensor = std::move(flag_tensor);
        owned->d_flag = d_flag;
        Entry* entry = owned.get();
        table.emplace(key, std::move(owned));
        tls_device = device;
        tls_key = key;
        tls_entry = entry;
        return entry;
    }
};

StreamStatusCache& quantize_stream_status_cache()
{
    static auto* cache = new StreamStatusCache();
    return *cache;
}

__device__ __forceinline__ half decode_3inst_rt(int cb, uint32_t state)
{
    if (cb == 0) return decode_3inst<0>(state);
    if (cb == 1) return decode_3inst<1>(state);
    return decode_3inst<2>(state);
}

// HIP lowers __syncthreads_or() through static LDS (256 B with the current
// toolchain). The compact K=2 kernel uses the entire 64 KiB per-block LDS
// budget for its two FP16 cost buffers, so any static LDS makes the launch
// attribute invalid on 64 KiB devices. On HIP, use dynamic scratch (which
// aliases dead cost/reduction storage) for the compact instantiation; CUDA's
// intrinsic uses a hardware barrier reduction and stays unchanged.
template <bool compact>
__device__ __forceinline__ int syncthreads_or_compact(int pred, uint8_t* shbuf)
{
    (void) shbuf;
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    if constexpr (compact)
    {
        int* scratch = (int*) shbuf;
        __syncthreads();
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const auto mask = __ballot_sync(__activemask(), pred != 0);
        if (lane == 0) scratch[warp] = (mask != 0) ? 1 : 0;
        __syncthreads();
        if (threadIdx.x == 0)
        {
            int result = 0;
            constexpr int kGroups = NUM_THREADS / 32;
            #pragma unroll
            for (int i = 0; i < kGroups; ++i) result |= scratch[i];
            scratch[0] = result;
        }
        __syncthreads();
        const int result = scratch[0];
        __syncthreads();
        return result;
    }
#endif
    return __syncthreads_or(pred);
}

} // namespace

template <int K, int cb, bool compact = false>
__global__ __launch_bounds__(NUM_THREADS, 1)
void cutlass_quantize_tiles_kernel
(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    half* __restrict__ temp_costs_ptr,
    uint8_t* __restrict__ temp_edges_ptr,
    size_t tile_edge_stride_bytes,
    int num_tiles,
    int* __restrict__ status_flags = nullptr
)
{
    extern __shared__ uint8_t shbuf[];
    uint8_t* sh = shbuf;

    const int thread = threadIdx.x;

    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    constexpr int row_bytes = quantize_edge_row_bytes(K);
    constexpr uint32_t MULT = cb_mult<cb>();
    constexpr uint32_t ADD = cb_add<cb>();
    constexpr uint32_t STEP_K = MULT << Kr;
    constexpr bool FP16_ACC = use_fp16_cost_acc<K>();

    // Persistent-CTA scratch slot indexed by blockIdx.x (<= num_sms), keeping the
    // active temp_edges working set L2-resident (<= 94 MiB on SM120 for K=4).
    uint8_t* tile_edges = temp_edges_ptr + (size_t) blockIdx.x * tile_edge_stride_bytes;

    // On 64 KiB devices the K=2 cost buffers fill LDS exactly. Read the tiny
    // input tile through the cache and reuse the dead cost buffer for reduction
    // scratch after the forward pass, keeping all DP costs in LDS.
    static_assert(!compact || K == 2);
    half* sh_input_tile = (half*) sh;
    if constexpr (!compact) sh += 256 * sizeof(half);
    half* sh_min = (half*) sh;
    int* sh_idx = (int*) (sh + 32 * sizeof(half));
    if constexpr (!compact) sh += 32 * (sizeof(half) + sizeof(int));

    // K >= mshk lets temp_costs fit in shmem, otherwise fall back to global temp buffer
    constexpr int mshk = 2;
    half* sh_temp_costs = (half*) sh;
    half* temp_costs = K >= mshk ? sh_temp_costs : temp_costs_ptr + (size_t) 2 * edges * blockIdx.x;
    half* temp_costs_inc = temp_costs + edges;

    // Extra 3 KiB shared reduction scratch for warp-uniform split-k (K=7: 2-way, K=8: 4-way)
    half* sh_part_err = (K >= 7) ? (sh_temp_costs + 2 * edges) : nullptr;
    uint8_t* sh_part_k = (K >= 7) ? ((uint8_t*) (sh_part_err + NUM_THREADS)) : nullptr;

    // Precompute the 64 codebook entries owned by this thread as 32 packed half2
    // registers ONCE per persistent CTA (reused across all tiles assigned to this CTA).
    // Packing as half2[32] keeps the entire 65,536-entry codebook in 32 32-bit
    // registers with zero register spills across all K=1..8.
    half2 reg_tab[32];
    if constexpr (K <= 5)
    {
        constexpr int M = edges / NUM_THREADS; // 32(K=1), 16(K=2), 8(K=3), 4(K=4), 2(K=5)
        constexpr int TILE_M = MIN(M, max_q);  // 2(K=1), 4(K=2), 8(K=3), 4(K=4), 2(K=5)
        constexpr int N_GROUPS = M / TILE_M;   // 16(K=1), 4(K=2), 1(K=3..5)
        constexpr int PAIRS = TILE_M / 2;
        static_assert(N_GROUPS * max_q * PAIRS == 32);

        const int base_e = thread * M;
        #pragma unroll
        for (int g = 0; g < N_GROUPS; ++g)
        {
            uint32_t x_k = (uint32_t) (base_e + g * TILE_M) * MULT + ADD;
            #pragma unroll
            for (int k = 0; k < max_q; ++k)
            {
                #pragma unroll
                for (int p = 0; p < PAIRS; ++p)
                {
                    reg_tab[(g * max_q + k) * PAIRS + p] = decode_premul_pair<cb>(
                        x_k + (uint32_t) (2 * p) * MULT,
                        x_k + (uint32_t) (2 * p + 1) * MULT
                    );
                }
                x_k += STEP_K;
            }
        }
    }
    else if constexpr (K == 6)
    {
        // K=6: edges=1024, max_q=64 -> 1 edge/thread, 32 pairs of (k, k+1)
        uint32_t x_k = (uint32_t) thread * MULT + ADD;
        #pragma unroll
        for (int p = 0; p < 32; ++p)
        {
            reg_tab[p] = decode_premul_pair<cb>(x_k, x_k + STEP_K);
            x_k += 2u * STEP_K;
        }
    }
    else if constexpr (K == 7)
    {
        // K=7: edges=512, max_q=128 -> 2-way warp-uniform split-k (sid = thread >> 9)
        const int sid = thread >> 9;
        const int out_e = thread & 511;
        uint32_t x_k = (uint32_t) out_e * MULT + ADD + (uint32_t) (sid * 64) * STEP_K;
        #pragma unroll
        for (int p = 0; p < 32; ++p)
        {
            reg_tab[p] = decode_premul_pair<cb>(x_k, x_k + STEP_K);
            x_k += 2u * STEP_K;
        }
    }
    else // K == 8
    {
        // K=8: edges=256, max_q=256 -> 4-way warp-uniform split-k (sid = thread >> 8)
        const int sid = thread >> 8;
        const int out_e = thread & 255;
        uint32_t x_k = (uint32_t) out_e * MULT + ADD + (uint32_t) (sid * 64) * STEP_K;
        #pragma unroll
        for (int p = 0; p < 32; ++p)
        {
            reg_tab[p] = decode_premul_pair<cb>(x_k, x_k + STEP_K);
            x_k += 2u * STEP_K;
        }
    }

    const half2 hinf2 = __half2half2(H_INF);

    for (int tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x)
    {
        {
            const float* input_tile = input_tiles_ptr + (size_t) 256 * tile_idx;
            int nonfinite = 0;
            if (thread < 256)
            {
                const float v = input_tile[thread];
                nonfinite = !isfinite(v);
                if constexpr (!compact) sh_input_tile[thread] = __float2half_rn(v);
            }
            if (syncthreads_or_compact<compact>(nonfinite, shbuf))
            {
                if (thread == 0)
                {
                    float* out_tile = output_tiles_ptr + (size_t) 256 * tile_idx;
                    uint16_t* out_idx = output_indices_ptr + (size_t) 256 * tile_idx;
                    #pragma unroll 1
                    for (int ri = 0; ri < 256; ++ri)
                    {
                        out_tile[ri] = __int_as_float(0x7fc00000);
                        out_idx[ri] = 0;
                    }
                    if (status_flags) atomicOr(status_flags, EXL3_STATUS_NONFINITE);
                }
                __syncthreads();
                continue;
            }
        }

        auto input_half_at = [&](int ri) -> half
        {
            if constexpr (compact) return __float2half_rn(input_tiles_ptr[(size_t) 256 * tile_idx + ri]);
            else return sh_input_tile[ri];
        };

        auto argmin_cost = [&]()
        {
            half local_min = H_INF;
            int local_idx = -1;
            uint32_t local_key = 0xffffffffu;

            if constexpr (K == 6)
            {
                // Transposed temp_costs layout: edge e stored at ((e & 15) << 6) | (e >> 4)
                const int slot = ((thread & 15) << 6) | (thread >> 4);
                half v = temp_costs[slot];
                if (__hlt(v, H_INF))
                {
                    local_min = v;
                    local_idx = thread;
                    local_key = argmin_tie_key(thread);
                }
            }
            else if constexpr (K == 7)
            {
                // Transposed temp_costs layout: edge e stored at ((e & 3) << 7) | (e >> 2)
                if (thread < 512)
                {
                    const int slot = ((thread & 3) << 7) | (thread >> 2);
                    half v = temp_costs[slot];
                    if (__hlt(v, H_INF))
                    {
                        local_min = v;
                        local_idx = thread;
                        local_key = argmin_tie_key(thread);
                    }
                }
            }
            else
            {
                #pragma unroll
                for (int e = thread; e < edges; e += NUM_THREADS)
                {
                    half v = temp_costs[e];
                    if (__hlt(v, H_INF))
                    {
                        uint32_t key = argmin_tie_key(e);
                        if (__hlt(v, local_min) || (__heq(v, local_min) && key < local_key))
                        {
                            local_min = v;
                            local_idx = e;
                            local_key = key;
                        }
                    }
                }
            }
            // In compact mode (K == 2 on 64 KiB LDS), sh_min/sh_idx alias the start of
            // temp_costs (slot 0), so ensure all warps finish reading temp_costs before
            // any warp writes reduction scratch.
            if constexpr (compact) __syncthreads();

            const int lane_id = thread & 31;
            const int warp_id = thread >> 5;

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                half other_min = __shfl_down_sync(__activemask(), local_min, offset, 32);
                int other_idx = __shfl_down_sync(__activemask(), local_idx, offset, 32);
                uint32_t other_key = __shfl_down_sync(__activemask(), local_key, offset, 32);
                if (__hlt(other_min, local_min) || (__heq(other_min, local_min) && other_key < local_key))
                {
                    local_min = other_min;
                    local_idx = other_idx;
                    local_key = other_key;
                }
            }

            if (lane_id == 0)
            {
                sh_min[warp_id] = local_min;
                sh_idx[warp_id] = local_idx;
            }
            __syncthreads();

            if (warp_id == 0)
            {
                const bool valid = (lane_id * 32 < edges);
                local_min = valid ? sh_min[lane_id] : H_INF;
                local_idx = valid ? sh_idx[lane_id] : -1;
                local_key = (valid && local_idx >= 0) ? argmin_tie_key(local_idx) : 0xffffffffu;

                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                {
                    half other_min = __shfl_down_sync(__activemask(), local_min, offset, 32);
                    int other_idx = __shfl_down_sync(__activemask(), local_idx, offset, 32);
                    uint32_t other_key = __shfl_down_sync(__activemask(), local_key, offset, 32);
                    if (__hlt(other_min, local_min) || (__heq(other_min, local_min) && other_key < local_key))
                    {
                        local_min = other_min;
                        local_idx = other_idx;
                        local_key = other_key;
                    }
                }
            }

            return local_idx;
        };

        auto backward = [&](int roll, bool write, int edge)
        {
            if (thread == 0)
            {
                float* out_tile = output_tiles_ptr + (size_t) 256 * tile_idx;
                uint16_t* out_indices = output_indices_ptr + (size_t) 256 * tile_idx;
                for (int i = 255; i >= 0; --i)
                {
                    const int ri = (i + roll) & 255;

                    int k_val;
                    if constexpr (K <= 4)
                    {
                        uint8_t b = tile_edges[(size_t) ri * row_bytes + (edge >> 1)];
                        k_val = (edge & 1) ? (b >> 4) : (b & 0x0f);
                    }
                    else
                    {
                        k_val = (int) tile_edges[(size_t) ri * row_bytes + edge];
                    }
                    const int encoded = (k_val << Kr) | edge;
                    edge = encoded >> K;

                    if (write)
                    {
                        out_indices[ri] = (uint16_t) encoded;
                        out_tile[ri] = __half2float(decode_3inst<cb>(encoded));
                    }
                    else if (ri == 0) break;
                }
                sh_idx[0] = edge;
            }

            __syncthreads();
            edge = sh_idx[0];
            if constexpr (compact) __syncthreads();
            return edge;
        };

        int end_state = -1;
        for (int pass = 0; pass < 2; ++pass)
        {
            const int roll = (pass == 0) ? 128 : 0;
            const int pre_state = (pass == 0) ? -1 : end_state;
            const int store_from = (pass == 0) ? 128 : 0;
            const bool constrain = (pass != 0);

            auto run_step = [&](int i, bool is_first_rt, auto is_first_mode)
            {
                // is_first_mode: 1 = always first (peeled i=0), 0 = never first (peeled i>=1), -1 = runtime
                constexpr int MODE = decltype(is_first_mode)::value;
                const bool is_first = (MODE == 1) ? true : ((MODE == 0) ? false : is_first_rt);
                const int ri = (i + roll) & 255;
                const bool write_edges = (i >= store_from);

                half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;

                const half wh = input_half_at(ri);
                const float wf = __half2float(wh);
                const half2 wf2 = __half2half2(wh);
                uint8_t* row_edges = tile_edges + (size_t) ri * row_bytes;

                if constexpr (K <= 5)
                {
                    constexpr int M = edges / NUM_THREADS;
                    constexpr int TILE_M = MIN(M, max_q);
                    constexpr int N_GROUPS = M / TILE_M;
                    constexpr int PAIRS = TILE_M / 2;
                    constexpr int IN_SHIFT = 16 - 2 * K;
                    const int base_e = thread * M;

                    [[maybe_unused]] uint32_t nibble_acc = 0u;
                    [[maybe_unused]] int nibble_pos = 0;

                    #pragma unroll
                    for (int g = 0; g < N_GROUPS; ++g)
                    {
                        const int group_e = base_e + g * TILE_M;
                        const int in_low = group_e >> K;

                        if constexpr (!FP16_ACC)
                        {
                            float min_err[TILE_M];
                            int min_k[TILE_M];

                            #pragma unroll
                            for (int k = 0; k < max_q; ++k)
                            {
                                const int in_edge = (k << IN_SHIFT) | in_low;
                                const bool invalid = is_first && constrain && (in_edge != pre_state);
                                const float inc = is_first ? 0.0f : __half2float(temp_costs_inc[in_edge]);

                                #pragma unroll
                                for (int p = 0; p < PAIRS; ++p)
                                {
                                    float2 df = exl3_half2_to_float2(reg_tab[(g * max_q + k) * PAIRS + p]);
                                    float d0 = df.x - wf;
                                    float d1 = df.y - wf;
                                    float e0 = invalid ? H_INF_F : (is_first ? (d0 * d0) : fmaf(d0, d0, inc));
                                    float e1 = invalid ? H_INF_F : (is_first ? (d1 * d1) : fmaf(d1, d1, inc));
                                    if (k == 0)
                                    {
                                        min_err[2 * p] = e0;
                                        min_k[2 * p] = 0;
                                        min_err[2 * p + 1] = e1;
                                        min_k[2 * p + 1] = 0;
                                    }
                                    else
                                    {
                                        if (e0 < min_err[2 * p]) { min_err[2 * p] = e0; min_k[2 * p] = k; }
                                        if (e1 < min_err[2 * p + 1]) { min_err[2 * p + 1] = e1; min_k[2 * p + 1] = k; }
                                    }
                                }
                            }

                            #pragma unroll
                            for (int p = 0; p < PAIRS; ++p)
                            {
                                ((half2*) (temp_costs + group_e))[p] = __halves2half2(
                                    __float2half(min_err[2 * p]),
                                    __float2half(min_err[2 * p + 1])
                                );
                            }

                            if (write_edges)
                            {
                                if constexpr (K <= 4)
                                {
                                    if constexpr (TILE_M == 8)
                                    {
                                        uint32_t pk = ((uint32_t) min_k[0])
                                                    | ((uint32_t) min_k[1] << 4)
                                                    | ((uint32_t) min_k[2] << 8)
                                                    | ((uint32_t) min_k[3] << 12)
                                                    | ((uint32_t) min_k[4] << 16)
                                                    | ((uint32_t) min_k[5] << 20)
                                                    | ((uint32_t) min_k[6] << 24)
                                                    | ((uint32_t) min_k[7] << 28);
                                        ((uint32_t*) (row_edges + (group_e >> 1)))[0] = pk;
                                    }
                                    else if constexpr (K == 4) // TILE_M == 4, N_GROUPS == 1
                                    {
                                        uint16_t pk = (uint16_t) (min_k[0] | (min_k[1] << 4) | (min_k[2] << 8) | (min_k[3] << 12));
                                        ((uint16_t*) (row_edges + (group_e >> 1)))[0] = pk;
                                    }
                                    else
                                    {
                                        #pragma unroll
                                        for (int m = 0; m < TILE_M; ++m)
                                        {
                                            nibble_acc |= ((uint32_t) min_k[m]) << (nibble_pos * 4);
                                            ++nibble_pos;
                                        }
                                        if (nibble_pos == 8)
                                        {
                                            int flush_e = group_e + TILE_M - 8;
                                            ((uint32_t*) (row_edges + (flush_e >> 1)))[0] = nibble_acc;
                                            nibble_acc = 0u;
                                            nibble_pos = 0;
                                        }
                                    }
                                }
                                else // K == 5, TILE_M == 2
                                {
                                    uint16_t pk = (uint16_t) (min_k[0] | (min_k[1] << 8));
                                    ((uint16_t*) (row_edges + group_e))[0] = pk;
                                }
                            }
                        }
                        else // FP16_ACC (SM80+ CUDA native half2)
                        {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
                            half2 me[PAIRS];
                            uint32_t mk[PAIRS];

                            if (is_first)
                            {
                                #pragma unroll
                                for (int k = 0; k < max_q; ++k)
                                {
                                    const int in_edge = (k << IN_SHIFT) | in_low;
                                    const bool invalid = constrain && (in_edge != pre_state);
                                    const uint32_t kk = (uint32_t) k | ((uint32_t) k << 16);

                                    #pragma unroll
                                    for (int p = 0; p < PAIRS; ++p)
                                    {
                                        half2 dh2 = __hsub2(reg_tab[(g * max_q + k) * PAIRS + p], wf2);
                                        half2 err2 = invalid ? hinf2 : __hmul2(dh2, dh2);
                                        if (k == 0)
                                        {
                                            me[p] = err2;
                                            mk[p] = 0u;
                                        }
                                        else
                                        {
                                            uint32_t mask = __hlt2_mask(err2, me[p]);
                                            me[p] = __hmin2(err2, me[p]);
                                            mk[p] = exl3_lop3_sel(kk, mk[p], mask);
                                        }
                                    }
                                }
                            }
                            else
                            {
                                {
                                    const half2 inc2 = __half2half2(temp_costs_inc[in_low]);
                                    #pragma unroll
                                    for (int p = 0; p < PAIRS; ++p)
                                    {
                                        half2 dh2 = __hsub2(reg_tab[(g * max_q) * PAIRS + p], wf2);
                                        me[p] = __hfma2(dh2, dh2, inc2);
                                        mk[p] = 0u;
                                    }
                                }
                                #pragma unroll
                                for (int k = 1; k < max_q; ++k)
                                {
                                    const half2 inc2 = __half2half2(temp_costs_inc[(k << IN_SHIFT) | in_low]);
                                    const uint32_t kk = (uint32_t) k | ((uint32_t) k << 16);

                                    #pragma unroll
                                    for (int p = 0; p < PAIRS; ++p)
                                    {
                                        half2 dh2 = __hsub2(reg_tab[(g * max_q + k) * PAIRS + p], wf2);
                                        half2 err2 = __hfma2(dh2, dh2, inc2);
                                        uint32_t mask = __hlt2_mask(err2, me[p]);
                                        me[p] = __hmin2(err2, me[p]);
                                        mk[p] = exl3_lop3_sel(kk, mk[p], mask);
                                    }
                                }
                            }

                            if constexpr (PAIRS == 4)
                            {
                                uint4 v;
                                memcpy(&v, me, 16);
                                ((uint4*) (temp_costs + group_e))[0] = v;
                            }
                            else if constexpr (PAIRS == 2)
                            {
                                uint2 v;
                                memcpy(&v, me, 8);
                                ((uint2*) (temp_costs + group_e))[0] = v;
                            }
                            else
                            {
                                ((half2*) (temp_costs + group_e))[0] = me[0];
                            }

                            if (write_edges)
                            {
                                auto pack2_nib = [](uint32_t k2) -> uint32_t {
                                    return (k2 & 0xfu) | ((k2 >> 12) & 0xf0u);
                                };
                                if constexpr (K <= 4)
                                {
                                    if constexpr (PAIRS == 4)
                                    {
                                        uint32_t pk = pack2_nib(mk[0])
                                                    | (pack2_nib(mk[1]) << 8)
                                                    | (pack2_nib(mk[2]) << 16)
                                                    | (pack2_nib(mk[3]) << 24);
                                        ((uint32_t*) (row_edges + (group_e >> 1)))[0] = pk;
                                    }
                                    else if constexpr (K == 4)
                                    {
                                        uint16_t pk = (uint16_t) (pack2_nib(mk[0]) | (pack2_nib(mk[1]) << 8));
                                        ((uint16_t*) (row_edges + (group_e >> 1)))[0] = pk;
                                    }
                                    else
                                    {
                                        #pragma unroll
                                        for (int p = 0; p < PAIRS; ++p)
                                        {
                                            nibble_acc |= pack2_nib(mk[p]) << (nibble_pos * 4);
                                            nibble_pos += 2;
                                        }
                                        if (nibble_pos == 8)
                                        {
                                            int flush_e = group_e + TILE_M - 8;
                                            ((uint32_t*) (row_edges + (flush_e >> 1)))[0] = nibble_acc;
                                            nibble_acc = 0u;
                                            nibble_pos = 0;
                                        }
                                    }
                                }
                                else // K == 5, PAIRS == 1
                                {
                                    uint16_t pk = (uint16_t) ((mk[0] & 0xffu) | ((mk[0] >> 8) & 0xff00u));
                                    ((uint16_t*) (row_edges + group_e))[0] = pk;
                                }
                            }
#endif
                        }
                    }
                }
                else if constexpr (K == 6)
                {
                    // K=6: transposed temp_costs so in_edge = (k << 4) | in_low sits at in_low * 64 + k.
                    const int in_low = thread >> 6;
                    const int store_slot = ((thread & 15) << 6) | (thread >> 4);
                    const half2* inc_ptr = (const half2*) (temp_costs_inc + (in_low << 6));

                    if constexpr (!FP16_ACC)
                    {
                        float min_err = H_INF_F;
                        int min_k = 0;
                        #pragma unroll
                        for (int p = 0; p < 32; ++p)
                        {
                            const int k0 = 2 * p;
                            float2 df = exl3_half2_to_float2(reg_tab[p]);
                            float d0 = df.x - wf;
                            float d1 = df.y - wf;
                            float e0, e1;
                            if (is_first)
                            {
                                e0 = (constrain && (((k0 << 4) | in_low) != pre_state)) ? H_INF_F : (d0 * d0);
                                e1 = (constrain && ((((k0 + 1) << 4) | in_low) != pre_state)) ? H_INF_F : (d1 * d1);
                            }
                            else
                            {
                                float2 inc_f2 = exl3_half2_to_float2(inc_ptr[p]);
                                e0 = fmaf(d0, d0, inc_f2.x);
                                e1 = fmaf(d1, d1, inc_f2.y);
                            }
                            if (p == 0 || e0 < min_err) { min_err = e0; min_k = k0; }
                            if (e1 < min_err) { min_err = e1; min_k = k0 + 1; }
                        }
                        temp_costs[store_slot] = __float2half(min_err);
                        if (write_edges) row_edges[thread] = (uint8_t) min_k;
                    }
                    else
                    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
                        half2 me;
                        uint32_t mk;
                        if (is_first)
                        {
                            me = hinf2;
                            mk = 0u;
                            #pragma unroll
                            for (int p = 0; p < 32; ++p)
                            {
                                const int k0 = 2 * p;
                                half2 dh2 = __hsub2(reg_tab[p], wf2);
                                half2 sq = __hmul2(dh2, dh2);
                                half e0 = (constrain && (((k0 << 4) | in_low) != pre_state)) ? H_INF : __low2half(sq);
                                half e1 = (constrain && ((((k0 + 1) << 4) | in_low) != pre_state)) ? H_INF : __high2half(sq);
                                half2 err2 = __halves2half2(e0, e1);
                                uint32_t k2 = (uint32_t) k0 | ((uint32_t) (k0 + 1) << 16);
                                if (p == 0) { me = err2; mk = k2; }
                                else
                                {
                                    uint32_t mask = __hlt2_mask(err2, me);
                                    me = __hmin2(err2, me);
                                    mk = exl3_lop3_sel(k2, mk, mask);
                                }
                            }
                        }
                        else
                        {
                            half2 d0 = __hsub2(reg_tab[0], wf2);
                            me = __hfma2(d0, d0, inc_ptr[0]);
                            mk = 0u | (1u << 16);
                            #pragma unroll
                            for (int p = 1; p < 32; ++p)
                            {
                                const int k0 = 2 * p;
                                half2 dh2 = __hsub2(reg_tab[p], wf2);
                                half2 err2 = __hfma2(dh2, dh2, inc_ptr[p]);
                                uint32_t k2 = (uint32_t) k0 | ((uint32_t) (k0 + 1) << 16);
                                uint32_t mask = __hlt2_mask(err2, me);
                                me = __hmin2(err2, me);
                                mk = exl3_lop3_sel(k2, mk, mask);
                            }
                        }
                        half lo = __low2half(me), hi = __high2half(me);
                        int klo = (int) (mk & 0xffffu);
                        int khi = (int) (mk >> 16);
                        bool pick_hi = __hlt(hi, lo) || (__heq(hi, lo) && khi < klo);
                        temp_costs[store_slot] = pick_hi ? hi : lo;
                        if (write_edges) row_edges[thread] = (uint8_t) (pick_hi ? khi : klo);
#endif
                    }
                }
                else // K == 7 (2-way split-k) or K == 8 (4-way split-k), warp-uniform!
                {
                    constexpr int SPLIT = (K == 7) ? 2 : 4;
                    constexpr int EDGE_MASK = edges - 1;
                    constexpr int IN_SHIFT = 16 - 2 * K; // 2 for K=7, 0 for K=8
                    const int sid = thread >> (K == 7 ? 9 : 8);
                    const int out_e = thread & EDGE_MASK;
                    const int in_low = (K == 7) ? (out_e >> 7) : 0;
                    const int k_start = sid * 64;
                    const half2* inc_ptr = (K == 7)
                        ? (const half2*) (temp_costs_inc + (in_low << 7) + k_start)
                        : (const half2*) (temp_costs_inc + k_start);

                    if constexpr (!FP16_ACC)
                    {
                        float f_min = H_INF_F;
                        int min_k = k_start;
                        #pragma unroll
                        for (int p = 0; p < 32; ++p)
                        {
                            const int k0 = k_start + 2 * p;
                            float2 df = exl3_half2_to_float2(reg_tab[p]);
                            float d0 = df.x - wf;
                            float d1 = df.y - wf;
                            float e0, e1;
                            if (is_first)
                            {
                                e0 = (constrain && (((k0 << IN_SHIFT) | in_low) != pre_state)) ? H_INF_F : (d0 * d0);
                                e1 = (constrain && ((((k0 + 1) << IN_SHIFT) | in_low) != pre_state)) ? H_INF_F : (d1 * d1);
                            }
                            else
                            {
                                float2 inc_f2 = exl3_half2_to_float2(inc_ptr[p]);
                                e0 = fmaf(d0, d0, inc_f2.x);
                                e1 = fmaf(d1, d1, inc_f2.y);
                            }
                            if (p == 0 || e0 < f_min) { f_min = e0; min_k = k0; }
                            if (e1 < f_min) { f_min = e1; min_k = k0 + 1; }
                        }
                        ((float*) sh_part_err)[thread] = f_min;
                        ((uint8_t*) (sh_part_err + 2 * NUM_THREADS))[thread] = (uint8_t) min_k;
                        __syncthreads();
                        if (sid == 0)
                        {
                            float bm = ((float*) sh_part_err)[out_e];
                            uint8_t bk = ((uint8_t*) (sh_part_err + 2 * NUM_THREADS))[out_e];
                            #pragma unroll
                            for (int s = 1; s < SPLIT; ++s)
                            {
                                float v = ((float*) sh_part_err)[s * edges + out_e];
                                if (v < bm)
                                {
                                    bm = v;
                                    bk = ((uint8_t*) (sh_part_err + 2 * NUM_THREADS))[s * edges + out_e];
                                }
                            }
                            const int store_slot = (K == 7) ? (((out_e & 3) << 7) | (out_e >> 2)) : out_e;
                            temp_costs[store_slot] = __float2half(bm);
                            if (write_edges) row_edges[out_e] = bk;
                        }
                    }
                    else
                    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM)
                        half2 me;
                        uint32_t mk;
                        if (is_first)
                        {
                            me = hinf2;
                            mk = 0u;
                            #pragma unroll
                            for (int p = 0; p < 32; ++p)
                            {
                                const int k0 = k_start + 2 * p;
                                half2 dh2 = __hsub2(reg_tab[p], wf2);
                                half2 sq = __hmul2(dh2, dh2);
                                half e0 = (constrain && (((k0 << IN_SHIFT) | in_low) != pre_state)) ? H_INF : __low2half(sq);
                                half e1 = (constrain && ((((k0 + 1) << IN_SHIFT) | in_low) != pre_state)) ? H_INF : __high2half(sq);
                                half2 err2 = __halves2half2(e0, e1);
                                uint32_t k2 = (uint32_t) k0 | ((uint32_t) (k0 + 1) << 16);
                                if (p == 0) { me = err2; mk = k2; }
                                else
                                {
                                    uint32_t mask = __hlt2_mask(err2, me);
                                    me = __hmin2(err2, me);
                                    mk = exl3_lop3_sel(k2, mk, mask);
                                }
                            }
                        }
                        else
                        {
                            half2 d0 = __hsub2(reg_tab[0], wf2);
                            me = __hfma2(d0, d0, inc_ptr[0]);
                            mk = (uint32_t) k_start | ((uint32_t) (k_start + 1) << 16);
                            #pragma unroll
                            for (int p = 1; p < 32; ++p)
                            {
                                const int k0 = k_start + 2 * p;
                                half2 dh2 = __hsub2(reg_tab[p], wf2);
                                half2 err2 = __hfma2(dh2, dh2, inc_ptr[p]);
                                uint32_t k2 = (uint32_t) k0 | ((uint32_t) (k0 + 1) << 16);
                                uint32_t mask = __hlt2_mask(err2, me);
                                me = __hmin2(err2, me);
                                mk = exl3_lop3_sel(k2, mk, mask);
                            }
                        }
                        half lo = __low2half(me), hi = __high2half(me);
                        int klo = (int) (mk & 0xffffu);
                        int khi = (int) (mk >> 16);
                        bool pick_hi = __hlt(hi, lo) || (__heq(hi, lo) && khi < klo);
                        sh_part_err[thread] = pick_hi ? hi : lo;
                        sh_part_k[thread] = (uint8_t) (pick_hi ? khi : klo);
                        __syncthreads();
                        if (sid == 0)
                        {
                            half bm = sh_part_err[out_e];
                            uint8_t bk = sh_part_k[out_e];
                            #pragma unroll
                            for (int s = 1; s < SPLIT; ++s)
                            {
                                half v = sh_part_err[s * edges + out_e];
                                if (__hlt(v, bm))
                                {
                                    bm = v;
                                    bk = sh_part_k[s * edges + out_e];
                                }
                            }
                            const int store_slot = (K == 7) ? (((out_e & 3) << 7) | (out_e >> 2)) : out_e;
                            temp_costs[store_slot] = bm;
                            if (write_edges) row_edges[out_e] = bk;
                        }
#endif
                    }
                }

                // Next iteration depends on costs computed by current iteration
                __syncthreads();
            };

            // Peel i = 0 on FP16_ACC (except K=7 where a single loop keeps 0 spills)
            // so the 255-step DP loop has zero branch overhead on is_first.
            if constexpr (FP16_ACC && K != 7)
            {
                run_step(0, true, std::integral_constant<int, 1>{});
                for (int i = 1; i < 256; ++i)
                {
                    run_step(i, false, std::integral_constant<int, 0>{});
                }
            }
            else
            {
                for (int i = 0; i < 256; ++i)
                {
                    run_step(i, i == 0, std::integral_constant<int, -1>{});
                }
            }

            if (pass == 0)
            {
                end_state = argmin_cost();
                if (syncthreads_or_compact<compact>(thread == 0 && end_state < 0, shbuf))
                {
                    if (thread == 0)
                    {
                        float* out_tile = output_tiles_ptr + (size_t) 256 * tile_idx;
                        uint16_t* out_idx = output_indices_ptr + (size_t) 256 * tile_idx;
                        #pragma unroll 1
                        for (int ri = 0; ri < 256; ++ri)
                        {
                            out_tile[ri] = __int_as_float(0x7fc00000);
                            out_idx[ri] = 0;
                        }
                        if (status_flags) atomicOr(status_flags, EXL3_STATUS_SATURATED);
                    }
                    __syncthreads();
                    break;
                }
                end_state = backward(128, false, end_state);
            }
            else
            {
                int pass2_bad = 0;
                if (thread == 0)
                {
                    const int end_slot = (K == 6) ? (((end_state & 15) << 6) | (end_state >> 4))
                                       : (K == 7) ? (((end_state & 3) << 7) | (end_state >> 2))
                                                  : end_state;
                    pass2_bad = !__hlt(temp_costs[end_slot], H_INF);
                }
                bool sat = (syncthreads_or_compact<compact>(pass2_bad, shbuf) != 0);
                if (!sat)
                {
                    const int closed_state = backward(0, true, end_state);
                    sat = (closed_state != end_state);
                }
                if (sat)
                {
                    if (thread == 0)
                    {
                        float* out_tile = output_tiles_ptr + (size_t) 256 * tile_idx;
                        uint16_t* out_idx = output_indices_ptr + (size_t) 256 * tile_idx;
                        #pragma unroll 1
                        for (int ri = 0; ri < 256; ++ri)
                        {
                            out_tile[ri] = __int_as_float(0x7fc00000);
                            out_idx[ri] = 0;
                        }
                        if (status_flags) atomicOr(status_flags, EXL3_STATUS_SATURATED);
                    }
                    __syncthreads();
                }
            }
        }
    }
}

// Asynchronous proven-bounded rescaled fallback for finite tiles whose FP16
// cumulative costs saturated in the fast kernel.
// Every codebook entry satisfies |d| < 4.0 across all 3 codebooks. Clamping
// wc = clamp(w, -4.0, 4.0) yields the state-equivalent non-negative shifted cost
//   e_ri(d) = (d - wc) * (d + wc - 2*w) == (d - w)^2 - (wc - w)^2 >= 0
// bounded above by M_ri = (|w| <= 4) ? (|w| + 4)^2 : 16*|w|.
// Dividing by S = max(1.0, sum(M_ri) / 16384.0) guarantees every 256-step
// cumulative cost stays in [0, 16384 + rounding] << 65504 (FP16 max) inside the
// existing half temp_costs buffer for all finite float32 inputs in [-FLT_MAX, +FLT_MAX].
__global__ __launch_bounds__(NUM_THREADS, 1)
void cutlass_quantize_tiles_rescaled_kernel
(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    half* __restrict__ temp_costs_ptr,
    uint8_t* __restrict__ temp_edges_ptr,
    int num_tiles,
    int K,
    int cb,
    int* __restrict__ status_flags
)
{
    const int flags = *status_flags;
    if (flags == 0) return;
    // Ensure all warps have observed *status_flags before thread 0 can clear it.
    __syncthreads();

    const int thread = threadIdx.x;
    // If any tile in the batch had non-finite (NaN/Inf) inputs, poison every
    // non-finite tile with qNaN weights and zeroed indices (fail-closed). A batch
    // can also contain finite tiles whose FP16 costs saturated, so fall through to
    // the rescaled pass below instead of returning; it skips non-finite tiles.
    if ((flags & EXL3_STATUS_NONFINITE) != 0)
    {
        for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx)
        {
            const float* input_tile = input_tiles_ptr + (size_t) 256 * tile_idx;
            const int bad = (thread < 256) ? (!isfinite(input_tile[thread])) : 0;
            if (__syncthreads_or(bad))
            {
                if (thread < 256)
                {
                    const size_t out_off = (size_t) 256 * tile_idx + thread;
                    output_tiles_ptr[out_off] = __int_as_float(0x7fc00000);
                    output_indices_ptr[out_off] = 0;
                }
                __syncthreads();
            }
        }
    }
    if ((flags & EXL3_STATUS_SATURATED) == 0)
    {
        if (thread == 0) *status_flags = 0;
        return;
    }

    __shared__ float sh_in[256];
    __shared__ double sh_min[NUM_THREADS];
    __shared__ int sh_idx[NUM_THREADS];

    const int Kr = 16 - K;
    const int max_q = 1 << K;
    const int edges = 65536 >> K;
    const int row_bytes = (K <= 4) ? (edges >> 1) : edges;
    const double d_inf = __longlong_as_double(0x7ff0000000000000LL);

    uint8_t* tile_edges = temp_edges_ptr;
    half* tc = temp_costs_ptr;
    half* tc_inc = temp_costs_ptr + edges;

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx)
    {
        float* output_tile = output_tiles_ptr + (size_t) 256 * tile_idx;
        if (!isnan(output_tile[0])) continue;

        const float* input_tile = input_tiles_ptr + (size_t) 256 * tile_idx;
        uint16_t* output_indices = output_indices_ptr + (size_t) 256 * tile_idx;

        // Poisoned for non-finite input: stays poisoned, never re-solved.
        if (__syncthreads_or((thread < 256) ? !isfinite(input_tile[thread]) : 0)) continue;

        double m_val = 0.0;
        if (thread < 256)
        {
            const float v = input_tile[thread];
            sh_in[thread] = v;
            const double aw = fabs((double) v);
            m_val = (aw <= 4.0) ? ((aw + 4.0) * (aw + 4.0)) : (16.0 * aw);
        }
        sh_min[thread] = m_val;
        __syncthreads();

        for (int s = 128; s > 0; s >>= 1)
        {
            if (thread < s) sh_min[thread] += sh_min[thread + s];
            __syncthreads();
        }
        const double m_total = sh_min[0];
        const double inv_scale = (m_total > 16384.0) ? (16384.0 / m_total) : 1.0;
        __syncthreads();

        int end_state = -1;
        bool failed = false;

        for (int pass = 0; pass < 2; ++pass)
        {
            const int roll = (pass == 0) ? 128 : 0;
            const int pre_state = (pass == 0) ? -1 : end_state;
            const int store_from = (pass == 0) ? 128 : 0;
            const bool constrain = (pass != 0);

            for (int i = 0; i < 256; ++i)
            {
                const int ri = (i + roll) & 255;
                const bool write_edges = (i >= store_from);

                half* tmp = tc;
                tc = tc_inc;
                tc_inc = tmp;

                const double w = (double) sh_in[ri];
                const double wc = fmax(-4.0, fmin(4.0, w));
                uint8_t* row_edges = tile_edges + (size_t) ri * row_bytes;

                auto eval_edge = [&](int out_e, int& out_best_k) -> half
                {
                    double best_err = d_inf;
                    int best_k = -1;
                    for (int k = 0; k < max_q; ++k)
                    {
                        const int encoded = (k << Kr) | out_e;
                        const int in_edge = encoded >> K;
                        if (i == 0 && constrain && in_edge != pre_state) continue;
                        double inc = 0.0;
                        if (i > 0)
                        {
                            const half h_inc = tc_inc[in_edge];
                            if (!__hlt(h_inc, H_INF)) continue;
                            inc = (double) __half2float(h_inc);
                        }
                        const double d = (double) __half2float(decode_3inst_rt(cb, (uint32_t) encoded));
                        const double step_err = (d - wc) * (d + wc - 2.0 * w) * inv_scale;
                        const double total_err = inc + step_err;
                        if (total_err < best_err)
                        {
                            best_err = total_err;
                            best_k = k;
                        }
                    }
                    out_best_k = (best_k >= 0) ? best_k : 0;
                    return (best_k >= 0) ? __float2half((float) best_err) : H_INF;
                };

                if (K <= 4)
                {
                    const int half_edges = edges >> 1;
                    for (int pair_e = thread; pair_e < half_edges; pair_e += NUM_THREADS)
                    {
                        int k0 = 0, k1 = 0;
                        const int e0 = pair_e << 1;
                        const int e1 = e0 | 1;
                        tc[e0] = eval_edge(e0, k0);
                        tc[e1] = eval_edge(e1, k1);
                        if (write_edges)
                            row_edges[pair_e] = (uint8_t) ((k0 & 0x0f) | ((k1 & 0x0f) << 4));
                    }
                }
                else
                {
                    for (int out_e = thread; out_e < edges; out_e += NUM_THREADS)
                    {
                        int bk = 0;
                        tc[out_e] = eval_edge(out_e, bk);
                        if (write_edges)
                            row_edges[out_e] = (uint8_t) bk;
                    }
                }
                __syncthreads();
            }

            if (pass == 0)
            {
                double local_min = d_inf;
                int local_idx = -1;
                for (int e = thread; e < edges; e += NUM_THREADS)
                {
                    const half hv = tc[e];
                    if (__hlt(hv, H_INF))
                    {
                        const double v = (double) __half2float(hv);
                        if (v < local_min || (v == local_min && (local_idx < 0 || e < local_idx)))
                        {
                            local_min = v;
                            local_idx = e;
                        }
                    }
                }
                sh_min[thread] = local_min;
                sh_idx[thread] = local_idx;
                __syncthreads();

                for (int stride = NUM_THREADS >> 1; stride > 0; stride >>= 1)
                {
                    if (thread < stride)
                    {
                        double om = sh_min[thread + stride];
                        int oi = sh_idx[thread + stride];
                        double lm = sh_min[thread];
                        int li = sh_idx[thread];
                        if (oi >= 0 && (li < 0 || om < lm || (om == lm && oi < li)))
                        {
                            sh_min[thread] = om;
                            sh_idx[thread] = oi;
                        }
                    }
                    __syncthreads();
                }

                if (thread == 0)
                {
                    int edge = sh_idx[0];
                    if (edge >= 0)
                    {
                        for (int i = 255; i >= 0; --i)
                        {
                            const int ri = (i + 128) & 255;
                            int k_val;
                            if (K <= 4)
                            {
                                uint8_t b = tile_edges[(size_t) ri * row_bytes + (edge >> 1)];
                                k_val = (edge & 1) ? (b >> 4) : (b & 0x0f);
                            }
                            else
                            {
                                k_val = (int) tile_edges[(size_t) ri * row_bytes + edge];
                            }
                            const int encoded = (k_val << Kr) | edge;
                            edge = encoded >> K;
                            if (ri == 0) break;
                        }
                    }
                    sh_idx[0] = edge;
                }
                __syncthreads();
                end_state = sh_idx[0];
                if (end_state < 0)
                {
                    failed = true;
                    break;
                }
            }
            else
            {
                if (thread == 0)
                {
                    int edge = end_state;
                    bool ok = __hlt(tc[end_state], H_INF);
                    if (ok)
                    {
                        for (int i = 255; i >= 0; --i)
                        {
                            const int ri = i;
                            int k_val;
                            if (K <= 4)
                            {
                                uint8_t b = tile_edges[(size_t) ri * row_bytes + (edge >> 1)];
                                k_val = (edge & 1) ? (b >> 4) : (b & 0x0f);
                            }
                            else
                            {
                                k_val = (int) tile_edges[(size_t) ri * row_bytes + edge];
                            }
                            const int encoded = (k_val << Kr) | edge;
                            edge = encoded >> K;
                            output_indices[ri] = (uint16_t) encoded;
                            output_tile[ri] = __half2float(decode_3inst_rt(cb, (uint32_t) encoded));
                        }
                        if (edge != end_state) ok = false;
                    }
                    if (!ok)
                    {
                        for (int ri = 0; ri < 256; ++ri)
                        {
                            output_tile[ri] = __int_as_float(0x7fc00000);
                            output_indices[ri] = 0;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (failed && thread < 256)
        {
            output_tile[thread] = __int_as_float(0x7fc00000);
            output_indices[thread] = 0;
        }
        __syncthreads();
    }

    if (thread == 0) *status_flags = 0;
}

#define __(i, cb) cutlass_quantize_tiles_kernel<i, cb>
constexpr auto quantize_tiles_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2)
};
#undef __

constexpr auto quantize_tiles_compact_instances = std::array
{
    cutlass_quantize_tiles_kernel<2, 0, true>,
    cutlass_quantize_tiles_kernel<2, 1, true>,
    cutlass_quantize_tiles_kernel<2, 2, true>
};

/*
Quantize batch of tiles

input_tiles: shape (n, 256), float
output_tiles: shape (n, 256), float
output_indices: shape (n, 256), uint16_t (unpacked)
temp_costs: shape (max_bsz, 2, 65536 >> K), half (scratch space for Viterbi algorithm)
temp_edges: shape (max_bsz, 256, 65536 >> K), int16 (legacy) OR
            shape (max_bsz, 256, edge_row_bytes(K)), uint8 (compact packed k-symbol scratch)
K: number of bits per weight (1..8)
*/

void quantize_tiles
(
    at::Tensor input_tiles,
    at::Tensor output_tiles,
    at::Tensor output_indices,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    int K,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input_tiles.device());
    const c10::cuda::CUDAStream cuda_stream = at::cuda::getCurrentCUDAStream();
    cudaStream_t stream = cuda_stream.stream();

    TORCH_CHECK(K >= 1 && K <= 8, "EXL3 quantize_tiles requires K in 1..8, got ", K);
    TORCH_CHECK_DIM(input_tiles, 2);
    TORCH_CHECK_SIZE(input_tiles, 1, 256);
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_tiles);
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_indices);
    TORCH_CHECK_DTYPE(input_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_indices, kShort);
    TORCH_CHECK(input_tiles.is_contiguous(), "input_tiles must be contiguous");
    TORCH_CHECK(output_tiles.is_contiguous(), "output_tiles must be contiguous");
    TORCH_CHECK(output_indices.is_contiguous(), "output_indices must be contiguous");

    const int edges = 65536 >> K;
    const int row_bytes = quantize_edge_row_bytes(K);
    const int threads = NUM_THREADS;

    const int num_tiles = input_tiles.size(0);
    if (!num_tiles) return;

    TORCH_CHECK_DTYPE(temp_costs, kHalf);
    TORCH_CHECK_DIM(temp_costs, 3);
    TORCH_CHECK_SIZE(temp_costs, 1, 2);
    TORCH_CHECK_SIZE(temp_costs, 2, edges);
    TORCH_CHECK(temp_costs.is_contiguous(), "temp_costs must be contiguous");

    TORCH_CHECK_DIM(temp_edges, 3);
    TORCH_CHECK_SIZE(temp_edges, 1, 256);
    TORCH_CHECK(temp_edges.is_contiguous(), "temp_edges must be contiguous");
    const bool compact_edges_buf = (temp_edges.dtype() == at::kByte);
    if (compact_edges_buf)
    {
        TORCH_CHECK_SIZE(temp_edges, 2, row_bytes);
    }
    else
    {
        TORCH_CHECK_DTYPE(temp_edges, kShort);
        TORCH_CHECK_SIZE(temp_edges, 2, edges);
    }
    const size_t tile_edge_stride_bytes = (size_t) temp_edges.stride(0) * (size_t) temp_edges.element_size();

    int device = -1;
    cudaError_t dev_err = cudaGetDevice(&device);
    if (dev_err != cudaSuccess)
    {
        (void) cudaGetLastError();
        TORCH_CHECK(false, "EXL3 quantize_tiles cudaGetDevice failed: ", cudaGetErrorString(dev_err));
    }
    const int num_sms = DevCtx::instance().get_num_sms(device);
    const int scratch_slots = (int) MIN(temp_costs.size(0), temp_edges.size(0));
    TORCH_CHECK(scratch_slots > 0, "temp scratch buffers must have positive batch size");
    const int grid_blocks = MIN(num_tiles, MIN(scratch_slots, num_sms));

    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;

    auto& cache = quantize_launch_cache();
    const int max_shmem = cache.get_max_shmem(device);
    TORCH_CHECK(max_shmem > 0, "EXL3 quantize_tiles could not query the device shared-memory limit.");

    // Resolve the kernel and its LDS layout once.
    const int kernel_idx = K - 1 + 8 * cb;
    const bool compact = K == 2 && max_shmem >= 65536 && max_shmem < 66240;
    // K=7,8 allocate 5 KiB (1024*float + 1024*uint8) for warp-uniform split-k reduction
    const int split_k_scratch = (K >= 7) ? (NUM_THREADS * (sizeof(float) + sizeof(uint8_t))) : 0;
    const int shmem = 2 * (65536 >> K) * sizeof(half) + (compact ? 0 : 704) + split_k_scratch;
    auto quantize_tiles_kernel_fn = compact ? quantize_tiles_compact_instances[cb]
                                            : quantize_tiles_kernel_instances[kernel_idx];

    // Reject unsupported configurations before the runtime can abort the process.
    TORCH_CHECK
    (
        shmem <= max_shmem,
        "EXL3 quantize_tiles needs ", shmem, " B of dynamic shared memory "
        "for K=", K, ", but this device allows at most ", max_shmem,
        " B per block. Use bits >= 3 for this codebook on this GPU."
    );

    const int attr_slot = compact ? (24 + cb) : kernel_idx;
    cache.ensure_dynamic_shmem(device, attr_slot, (const void*) quantize_tiles_kernel_fn, shmem, max_shmem);

    auto* status_entry = quantize_stream_status_cache().get_entry(device, cuda_stream);
    {
        // Serialize the host-side [fast, rescaled] launch pair on this (device, stream)
        // so concurrent threads sharing a CUDA stream never interleave across *d_flag.
        // Distinct streams own distinct Entry::launch_mtx (zero cross-stream contention).
        std::lock_guard<std::mutex> stream_pair_lock(status_entry->launch_mtx);

        // Persistent-CTA single launch processes all num_tiles while keeping the
        // temp_edges working set bounded to grid_blocks <= num_sms (L2-resident).
        quantize_tiles_kernel_fn<<<grid_blocks, threads, shmem, stream>>>
        (
            (const float*) input_tiles.data_ptr(),
            (float*) output_tiles.data_ptr(),
            (uint16_t*) output_indices.data_ptr(),
            (half*) temp_costs.data_ptr(),
            (uint8_t*) temp_edges.data_ptr(),
            tile_edge_stride_bytes,
            num_tiles,
            status_entry->d_flag
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            (void) cudaMemsetAsync(status_entry->d_flag, 0, sizeof(int), stream);
            (void) cudaGetLastError();
            TORCH_CHECK(
                false,
                "EXL3 quantize_tiles fast kernel launch failed: ",
                cudaGetErrorString(err)
            );
        }

        // Async 1-CTA bounded-rescaled fallback: on normal tiles (*d_flag == 0)
        // exits immediately (~1.5 us, zero host sync); on saturated extreme-outlier
        // tiles recomputes flagged tiles with proven-bounded rescaled DP and clears *d_flag.
        cutlass_quantize_tiles_rescaled_kernel<<<1, threads, 0, stream>>>
        (
            (const float*) input_tiles.data_ptr(),
            (float*) output_tiles.data_ptr(),
            (uint16_t*) output_indices.data_ptr(),
            (half*) temp_costs.data_ptr(),
            (uint8_t*) temp_edges.data_ptr(),
            num_tiles,
            K,
            cb,
            status_entry->d_flag
        );
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            (void) cudaMemsetAsync(status_entry->d_flag, 0, sizeof(int), stream);
            (void) cudaGetLastError();
            TORCH_CHECK(
                false,
                "EXL3 quantize_tiles rescaled fallback launch failed: ",
                cudaGetErrorString(err)
            );
        }
    }
}

template <typename T>
__global__ //__launch_bounds__(64)
void cutlass_decode_kernel
(
    const uint16_t* __restrict__ input_tiles_ptr,
    T* __restrict__ output_tiles_ptr,
    int cols,
    bool mcg,
    bool mul1
)
{
    int col = threadIdx.x + blockIdx.x * 64;
    if (col >= cols) return;
    int row = blockIdx.y;
    int idx = row * cols + col;

    uint32_t enc = (uint32_t) input_tiles_ptr[idx];
    half w;
    if (mcg)
        w = decode_3inst<1>(enc);
    else if (mul1)
        w = decode_3inst<2>(enc);
    else
        w = decode_3inst<0>(enc);

    if constexpr (std::is_same_v<T, float>)
        output_tiles_ptr[idx] = __half2float(w);
    else
        output_tiles_ptr[idx] = w;
}

/*
Decode tensor

input_indices: uint16_t
output_tiles: float or half
mcg: use mcg codebook
mul1: use mcg codebook
*/

void decode
(
    at::Tensor input_indices,
    at::Tensor output_tiles,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input_indices.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input_indices, 2);
    TORCH_CHECK_SHAPES_FULL(input_indices, output_tiles);
    TORCH_CHECK_DTYPE(input_indices, kShort);

    int rows = input_indices.size(0);
    int cols = input_indices.size(1);

    dim3 blockDim(64);
    dim3 gridDim(cols / 64, rows);

    if (output_tiles.dtype() == at::kFloat)
        cutlass_decode_kernel<<<gridDim, blockDim, 0, stream>>>
        (
            (const uint16_t*) input_indices.data_ptr(),
            (float*) output_tiles.data_ptr(),
            cols,
            mcg,
            mul1
        );
    else if (output_tiles.dtype() == at::kHalf)
        cutlass_decode_kernel<<<gridDim, blockDim, 0, stream>>>
        (
            (const uint16_t*) input_indices.data_ptr(),
            (half*) output_tiles.data_ptr(),
            cols,
            mcg,
            mul1
        );
}


#define NUM_THREADS_TD 1024
#define MAX_BINS 1024

__global__ __launch_bounds__(NUM_THREADS_TD)
void cutlass_test_distribution_kernel
(
    const float* __restrict__ input_ptr,
    float* __restrict__ dist_output_ptr,
    float* __restrict__ ref_output_ptr,
    uint64_t numel,
    uint64_t num_bins,
    float min_value,
    float max_value,
    bool mcg,
    bool mul1
)
{
    __shared__ int histogram[MAX_BINS];
    auto reset_histogram = [&]()
    {
        for (int i = threadIdx.x; i < num_bins; i += NUM_THREADS_TD)
            histogram[i] = 0;
        __syncthreads();
    };

    auto write_histogram = [&](float* output_ptr, uint64_t sc)
    {
        float scf = (float) sc;
        for (int i = threadIdx.x; i < num_bins; i += NUM_THREADS_TD)
            output_ptr[i] = ((float) histogram[i]) / scf;
        __syncthreads();
    };

    auto count = [&](float val)
    {
        val -= min_value;
        val /= (max_value - min_value);
        val *= (float) num_bins;
        int idx = (int) val;
        if (idx < 0) idx = 0;
        if (idx > num_bins - 1) idx = num_bins - 1;
        atomicAdd(&histogram[idx], 1);
    };

    if (ref_output_ptr)
    {
        reset_histogram();
        for (uint64_t i = threadIdx.x; i < 65536; i += NUM_THREADS_TD)
        {
            if (mcg)
                count(decode_3inst_f<1>((uint16_t) (i & 0xffff)));
            else if (mul1)
                count(decode_3inst_f<2>((uint16_t) (i & 0xffff)));
            else
                count(decode_3inst_f<0>((uint16_t) (i & 0xffff)));
        }
        __syncthreads();
        write_histogram(ref_output_ptr, 65536);
    }

    reset_histogram();
    for (uint64_t i = threadIdx.x; i < numel; i += NUM_THREADS_TD)
        count(input_ptr[i]);
    __syncthreads();
    write_histogram(dist_output_ptr, numel);
}

/*
Compare tensor distribution to codebook (not optimized)

input: tensor, float, any shape
dist_output: (empty) output histogram, float, shape (num_bins,)
ref_output, optional: (empty) output codebook histogram, float, shape (num_bins,)
*/

void test_distribution
(
    at::Tensor& input,
    at::Tensor& dist_output,
    const c10::optional<at::Tensor>& ref_output,
    float min_value,
    float max_value,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(input, kFloat);

    uint64_t numel = input.numel();
    float* ref_output_ptr = (float*) OPTPTR(ref_output);
    uint64_t num_bins = dist_output.numel();
    TORCH_CHECK(num_bins <= MAX_BINS, "Too many bins");
    if (ref_output_ptr)
        TORCH_CHECK(num_bins == ref_output.value().numel());

    cutlass_test_distribution_kernel<<<1, NUM_THREADS_TD, 0, stream>>>
    (
        (const float*) input.data_ptr(),
        (float*) dist_output.data_ptr(),
        (float*) ref_output_ptr,
        numel,
        num_bins,
        min_value,
        max_value,
        mcg,
        mul1
    );
}
