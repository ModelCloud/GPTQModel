/*
 * Modified by Neural Magic
 * Copyright (C) Marlin.2024 Elias Frantar
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Adapted from https://github.com/IST-DASLab/marlin
 */

#ifndef MARLIN_NAMESPACE_NAME
  #define MARLIN_NAMESPACE_NAME marlin
#endif

#ifndef MARLIN_GEMM_EXPORT_NAME
  #define MARLIN_GEMM_EXPORT_NAME gptq_marlin_gemm
#endif

#ifndef MARLIN_SCRATCH_SIZES_EXPORT_NAME
  #define MARLIN_SCRATCH_SIZES_EXPORT_NAME gptq_marlin_scratch_sizes
#endif

#ifndef MARLIN_ENABLE_FP16
  #define MARLIN_ENABLE_FP16 1
#endif

#ifndef MARLIN_ENABLE_BF16
  #define MARLIN_ENABLE_BF16 1
#endif

#if !MARLIN_ENABLE_FP16 && !MARLIN_ENABLE_BF16
  #error "At least one Marlin compute dtype must be enabled."
#endif

#include <ATen/ATen.h>
#include <ATen/DeviceGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/types.h>
#include <climits>
#include <cstdint>
#include <limits>
#include <mutex>
#include <tuple>
#include <vector>

#ifndef MARLIN_SHARED_MEM_GUARD_BYTES
#  define MARLIN_SHARED_MEM_GUARD_BYTES 0 // 512
#endif

#ifndef MARLIN_MULTI_BLOCK_SHARED_MEM_GUARD_BYTES
#  define MARLIN_MULTI_BLOCK_SHARED_MEM_GUARD_BYTES 0 // 1024
#endif

template <typename T, T v>
struct is_valid_value { static constexpr bool value = true; };

#include <c10/util/Float8_e8m0fnu.h>

#include "kernel.h"
#include "marlin_scratch.cuh"

#define STATIC_ASSERT_SCALAR_TYPE_VALID(scalar_t)               \
  static_assert(std::is_same<scalar_t, half>::value ||          \
                    std::is_same<scalar_t, nv_bfloat16>::value, \
                "only float16 and bfloat16 is supported");

namespace marlin {

__global__ void cutlass_MarlinDefault(MARLIN_KERNEL_PARAMS){};

using MarlinFuncPtr = void (*)(MARLIN_KERNEL_PARAMS);

// ``cudaFuncSetAttribute`` is a runtime API call that configures a static
// per-device kernel limit; calling it before every launch costs about a
// microsecond and shows up in decode dispatch.  Remember the largest dynamic
// shared-memory limit requested for each (device, kernel) pair and only raise
// it again when a launch needs more.
struct MarlinFuncAttrEntry {
  MarlinFuncPtr kernel;
  int device;
  int max_shared_mem;
};

void set_marlin_max_shared_mem(MarlinFuncPtr kernel, int device,
                               int max_shared_mem) {
  static std::mutex mutex;
  static std::vector<MarlinFuncAttrEntry> cache;
  std::lock_guard<std::mutex> lock(mutex);
  for (auto& entry : cache) {
    if (entry.kernel == kernel && entry.device == device) {
      if (entry.max_shared_mem >= max_shared_mem) {
        return;
      }
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           max_shared_mem);
      entry.max_shared_mem = max_shared_mem;
      return;
    }
  }
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       max_shared_mem);
  cache.push_back({kernel, device, max_shared_mem});
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800

__global__ void cutlass_permute_cols_kernel(int4 const* __restrict__ a_int4_ptr,
                                    int const* __restrict__ perm_int_ptr,
                                    int4* __restrict__ out_int4_ptr, int size_m,
                                    int size_k, int lda, int block_rows) {}

}  // namespace marlin

torch::Tensor MARLIN_GEMM_EXPORT_NAME(
    torch::Tensor& a, std::optional<torch::Tensor> c_or_none,
    torch::Tensor& b_q_weight,
    std::optional<torch::Tensor> const& b_bias_or_none, torch::Tensor& b_scales,
    std::optional<torch::Tensor> const& global_scale_or_none,
    std::optional<torch::Tensor> const& b_zeros_or_none,
    std::optional<torch::Tensor> const& g_idx_or_none,
    std::optional<torch::Tensor> const& perm_or_none, torch::Tensor& workspace,
    vllm::ScalarTypeId const& b_q_type_id, int64_t size_m, int64_t size_n,
    int64_t size_k, bool is_k_full, bool use_atomic_add, bool use_fp32_reduce,
    bool is_zp_float, std::optional<torch::Tensor> c_tmp_or_none,
    std::optional<torch::Tensor> a_tmp_or_none, int64_t thread_k_override,
    int64_t thread_n_override, int64_t num_threads_override) {
  TORCH_CHECK_NOT_IMPLEMENTED(false,
                              "marlin_gemm(..) requires CUDA_ARCH >= 8.0");
  return torch::empty({1, 1});
}

#else

// For a given "a" of size [M,K] performs a permutation of the K columns based
// on the given "perm" indices.
__global__ void cutlass_permute_cols_kernel(int4 const* __restrict__ a_int4_ptr,
                                    int const* __restrict__ perm_int_ptr,
                                    int4* __restrict__ out_int4_ptr, int size_m,
                                    int size_k, int lda, int block_rows) {
  auto start_row = block_rows * blockIdx.x;
  int finish_row = start_row + block_rows;
  if (finish_row > size_m) {
    finish_row = size_m;
  }
  int cur_block_rows = finish_row - start_row;

  int input_row_stride = lda * sizeof(half) / 16;
  int output_row_stride = size_k * sizeof(half) / 16;

  auto permute_row = [&](int row) {
    int iters = size_k / default_threads;
    int rest = size_k % default_threads;

    int input_offset = row * input_row_stride;
    int output_offset = row * output_row_stride;

    half const* a_row_half =
        reinterpret_cast<half const*>(a_int4_ptr + input_offset);
    half* out_half = reinterpret_cast<half*>(out_int4_ptr + output_offset);

    int base_k = 0;

    for (int i = 0; i < iters; i++) {
      auto cur_k = base_k + threadIdx.x;
      int src_pos = perm_int_ptr[cur_k];

      out_half[cur_k] = a_row_half[src_pos];

      base_k += default_threads;
    }

    if (rest) {
      if (threadIdx.x < rest) {
        auto cur_k = base_k + threadIdx.x;
        int src_pos = perm_int_ptr[cur_k];

        out_half[cur_k] = a_row_half[src_pos];
      }
    }
  };

  for (int i = 0; i < cur_block_rows; i++) {
    int cur_row = start_row + i;
    if (cur_row < size_m) {
      permute_row(cur_row);
    }
  }
}

typedef struct {
  int thread_k;
  int thread_n;
  int num_threads;
} thread_config_t;

thread_config_t small_batch_thread_configs[] = {
    // Ordered by priority

    // thread_k, thread_n, num_threads
    {128, 128, 256},
    {64, 128, 128},
    {128, 64, 128}};

thread_config_t large_batch_thread_configs[] = {
    // Ordered by priority

    // thread_k, thread_n, num_threads
    {64, 256, 256},
    {64, 128, 128},
    {128, 64, 128}};

thread_config_t full_sm80_small_batch_thread_configs[] = {
    // Near-full GA100 boards benefit from lighter tiles to create more work
    // across the observed 124 SMs without relying on 2 blocks/SM.
    {64, 128, 128},
    {128, 128, 256},
    {128, 64, 128}};

thread_config_t full_sm80_large_batch_thread_configs[] = {
    {64, 128, 128},
    {64, 256, 256},
    {128, 64, 128}};

thread_config_t full_sm80_heavy_batch_thread_configs[] = {
    {64, 256, 256},
    {64, 128, 128},
    {128, 64, 128}};

typedef struct {
  int blocks_per_sm;
  thread_config_t tb_cfg;
} exec_config_t;

bool marlin_prefers_full_sm80(int major_capability, int minor_capability,
                              int sms) {
  return major_capability == 8 && minor_capability == 0 && sms >= 124;
}

int marlin_full_sm80_exact_thread_m_blocks(int prob_m) {
  switch (prob_m) {
    case 96:
      return 2;
    case 160:
      return 2;
    default:
      return -1;
  }
}

struct marlin_device_info_t {
  int sms = 0;
  int max_shared_mem = 0;
  int major_capability = 0;
  int minor_capability = 0;
  // Probed once per device and read by the shape planner, so kernel selection
  // describes what the card can do instead of naming an architecture.
  int l2_cache_size = 0;
  int max_threads_per_sm = 0;
  bool has_tensor_memory = false;
};

// Tensor memory (tcgen05) exists on the datacenter Blackwell parts only.
// Consumer Blackwell (sm_120 and friends) does not have it.
inline bool has_tensor_memory_arch(int major_capability) {
  return major_capability == 10 || major_capability == 11;
}

// Ada's narrow-projection split path. Named so the planner can widen it later
// without another literal in the hot path.
inline bool narrow_splitk_arch(const marlin_device_info_t& info) {
  return info.major_capability == 8 && info.minor_capability == 9;
}

marlin_device_info_t query_marlin_device_info(int device) {
  marlin_device_info_t info;
  cudaDeviceGetAttribute(&info.sms, cudaDevAttrMultiProcessorCount, device);
  cudaDeviceGetAttribute(&info.max_shared_mem,
                         cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  cudaDeviceGetAttribute(&info.major_capability,
                         cudaDevAttrComputeCapabilityMajor, device);
  cudaDeviceGetAttribute(&info.minor_capability,
                         cudaDevAttrComputeCapabilityMinor, device);
  cudaDeviceGetAttribute(&info.l2_cache_size, cudaDevAttrL2CacheSize, device);
  cudaDeviceGetAttribute(&info.max_threads_per_sm,
                         cudaDevAttrMaxThreadsPerMultiProcessor, device);
  info.has_tensor_memory = has_tensor_memory_arch(info.major_capability);
  return info;
}

int marlin_device_count() {
  static std::mutex mutex;
  static int count = -1;
  std::lock_guard<std::mutex> lock(mutex);
  if (count < 0) {
    int detected = 0;
    if (cudaGetDeviceCount(&detected) != cudaSuccess || detected < 0) {
      detected = 0;
    }
    count = detected;
  }
  return count;
}

marlin_device_info_t get_marlin_device_info(int device) {
  // The cache is indexed by the caller's device number, and this is the first
  // caller that can receive an arbitrary Python integer: a negative index or a
  // huge one used to read/resize out of bounds.
  const int device_count = marlin_device_count();
  TORCH_CHECK(device >= 0 && device < device_count,
              "marlin device index ", device, " is out of range [0, ",
              device_count, ")");
  static std::mutex mutex;
  static std::vector<marlin_device_info_t> cache;
  std::lock_guard<std::mutex> lock(mutex);
  if (device >= static_cast<int>(cache.size())) {
    cache.resize(device + 1);
  }
  marlin_device_info_t& info = cache[device];
  if (info.sms == 0) {
    info = query_marlin_device_info(device);
  }
  return info;
}

int checked_kernel_dim(int64_t value, const char* name) {
  TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), name,
              " must fit in the Marlin int kernel ABI (got ", value, ")");
  return static_cast<int>(value);
}

int get_scales_cache_size(thread_config_t const& th_config, int prob_m,
                          int prob_n, int prob_k, int num_bits, int group_size,
                          bool has_act_order, bool is_k_full, int stages) {
  bool cache_scales_chunk = has_act_order && !is_k_full;

  int tb_n = th_config.thread_n;
  int tb_k = th_config.thread_k;

  // Get max scale groups per thread-block
  int tb_groups;
  if (group_size == -1) {
    tb_groups = 1;
  } else if (group_size == 0) {
    tb_groups = div_ceil(tb_k, 32);  // Worst case is 32 group size
  } else {
    tb_groups = div_ceil(tb_k, group_size);
  }

  if (cache_scales_chunk) {
    int load_groups =
        tb_groups * stages * 2;          // Chunk size is 2x pipeline over dim K
    load_groups = max(load_groups, 32);  // We load at least 32 scale groups
    return load_groups * tb_n * 2;
  } else {
    int tb_scales = tb_groups * tb_n * 2;

    return tb_scales * stages;
  }
}

int get_kernel_cache_size(thread_config_t const& th_config, int thread_m_blocks,
                          int prob_m, int prob_n, int prob_k, int num_bits,
                          int group_size, bool has_act_order, bool is_k_full,
                          int has_zp, int is_zp_float, int stages) {
  int pack_factor = 32 / num_bits;

  // Get B size
  int tb_k = th_config.thread_k;
  int tb_n = th_config.thread_n;
  int tb_m = thread_m_blocks * 16;
  int sh_a_size = stages * (tb_m * tb_k) * 2;
  int sh_b_size = stages * (tb_k * tb_n / pack_factor) * 4;
  int sh_red_size = tb_m * (tb_n + 8) * 2;
  // marlin_template.h stages the bias as FP32 (four columns per int4), so its
  // extent is ``thread_n_blocks * 16 / 4`` int4 = ``tb_n * 4`` bytes. The
  // host-side model must use the same size: a config the host accepts with the
  // old ``tb_n * 2`` term can need more dynamic shared memory than the launch
  // reserves, and the bias stage must not be counted as the 16-bit region.
  int sh_bias_size = tb_n * 4;
  int tmp_size = (sh_b_size > sh_red_size ? sh_b_size : sh_red_size) +
                 sh_bias_size;

  int sh_s_size =
      get_scales_cache_size(th_config, prob_m, prob_n, prob_k, num_bits,
                            group_size, has_act_order, is_k_full, stages);
  // ``g_idx_stage`` is ``tb_k / 4`` int4 in the kernel, i.e. ``tb_k * 4``
  // bytes per stage. The previous byte count dropped that 16-byte factor.
  int sh_g_idx_size = has_act_order && !is_k_full ? stages * tb_k * 4 : 0;
  int sh_zp_size = 0;
  if (has_zp) {
    if (is_zp_float)
      sh_zp_size = sh_s_size;
    else if (num_bits == 4)
      sh_zp_size = sh_s_size / 4;
    else if (num_bits == 8)
      sh_zp_size = sh_s_size / 2;
  }

  int total_size =
      tmp_size + sh_a_size + sh_s_size + sh_zp_size + sh_g_idx_size;

  return total_size;
}

bool is_valid_config(thread_config_t const& th_config, int thread_m_blocks,
                     int prob_m, int prob_n, int prob_k, int num_bits,
                     int group_size, bool has_act_order, bool is_k_full,
                     int has_zp, int is_zp_float, int stages,
                     int max_shared_mem) {
  // Sanity
  if (th_config.thread_k == -1 || th_config.thread_n == -1 ||
      th_config.num_threads == -1) {
    return false;
  }

  // Verify K/N are divisible by thread K/N
  if (prob_k % th_config.thread_k != 0 || prob_n % th_config.thread_n != 0) {
    return false;
  }

  // Verify min for thread K/N
  if (th_config.thread_n < min_thread_n || th_config.thread_k < min_thread_k) {
    return false;
  }

  // num_threads must be at least 128 (= 4 warps)
  if (th_config.num_threads < 128) {
    return false;
  }

  // Check that pipeline fits into cache
  int cache_size = get_kernel_cache_size(
      th_config, thread_m_blocks, prob_m, prob_n, prob_k, num_bits, group_size,
      has_act_order, is_k_full, has_zp, is_zp_float, stages);
  return cache_size + MARLIN_SHARED_MEM_GUARD_BYTES <= max_shared_mem;
}

// Hybrid tile-then-stripe schedule (#5222, ported from vllm-project/vllm#24722)
// is a prefill-only kernel. Each config is compiled twice: `hybrid=false` is
// the original Marlin schedule, and `hybrid=true` (64-row tiles only, see
// generate_kernels.py) first gives each threadblock whole output tiles over
// all of K, then stripes only the remainder along K.
//
// Limit: the host launches the hybrid kernel only for calls with at least
// MARLIN_HYBRID_MIN_ROWS (512) rows, i.e. prefill. Measured on a 124-SM A100
// (int4 g128, fp16/bf16, 7 shapes, 2 runs per build), the hybrid kernel was
// ~1 us slower per call at M=1 and up to 14% slower at M=64; at M=512 it was
// 1.04-1.11x faster in bf16 (6 of 7 shapes) and ~1% slower in fp16; at
// M >= 1024 it was 1.06x median (up to 1.20x) faster. At or below the limit the original kernel runs
// unchanged, so decode and small batches keep their speed and exact bits. The hybrid
// kernel sums K in a different order, so its output bits can differ from the
// original kernel's for the same input; it is deterministic.
constexpr int MARLIN_HYBRID_MIN_ROWS = 512;

template <typename scalar_t, vllm::ScalarTypeId w_type_id,
          vllm::ScalarTypeId s_type_id, int threads, int thread_m_blocks,
          int thread_n_blocks, int thread_k_blocks, bool m_block_size_8,
          int stages, int group_blocks, bool is_zp_float>
MarlinFuncPtr marlin_kernel_for_schedule(bool hybrid) {
  // Only 64-row tile configs have a hybrid instantiation; never name the
  // hybrid symbol for the others.
  if constexpr (thread_m_blocks == 4) {
    if (hybrid)
      return cutlass_Marlin<scalar_t, w_type_id, s_type_id, threads, thread_m_blocks,
                    thread_n_blocks, thread_k_blocks, m_block_size_8, stages,
                    group_blocks, is_zp_float, true>;
  }
  return cutlass_Marlin<scalar_t, w_type_id, s_type_id, threads, thread_m_blocks,
                thread_n_blocks, thread_k_blocks, m_block_size_8, stages,
                group_blocks, is_zp_float, false>;
}

  #define _GET_IF(W_TYPE, THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS,   \
                  M_BLOCK_SIZE_8, STAGES, GROUP_BLOCKS, NUM_THREADS,           \
                  IS_ZP_FLOAT)                                                 \
    else if (q_type == W_TYPE && thread_m_blocks == THREAD_M_BLOCKS &&         \
             thread_n_blocks == THREAD_N_BLOCKS &&                             \
             thread_k_blocks == THREAD_K_BLOCKS &&                             \
             m_block_size_8 == M_BLOCK_SIZE_8 &&                               \
             stages == STAGES && group_blocks == GROUP_BLOCKS &&               \
             num_threads == NUM_THREADS &&                                     \
             is_zp_float == IS_ZP_FLOAT) {                                     \
      constexpr auto S_TYPE =                                                  \
          W_TYPE == vllm::kFE2M1f                                              \
              ? (GROUP_BLOCKS == 1 ? vllm::kFE4M3fn : vllm::kFE8M0fnu)         \
              : ((W_TYPE == vllm::kFE4M3fn && GROUP_BLOCKS == 2)               \
                     ? vllm::kFE8M0fnu                                         \
                     : (std::is_same<scalar_t, half>::value                    \
                            ? vllm::kFloat16                                   \
                            : vllm::kBFloat16));                               \
      kernel = marlin_kernel_for_schedule<                                     \
          scalar_t, W_TYPE.id(), S_TYPE.id(), NUM_THREADS, THREAD_M_BLOCKS,    \
          THREAD_N_BLOCKS, THREAD_K_BLOCKS, M_BLOCK_SIZE_8, STAGES,            \
          GROUP_BLOCKS, IS_ZP_FLOAT>(hybrid);                                  \
    }

  // COMMON: cases for (group_blocks in [-1, 2, 4, 8] and is_zp_float == false)
  //         this is the most common cases
  // BIGGROUP: cases for big group size (group_blocks in [-1, 8])
  // FZP: cases for float-zero-point (is_zp_float = true)
  // ACT: cases for act order case (group_blocks == 0)
  // FP4: cases for nvfp4(e2m1) (group_blocks == 1)
  #define COMMON_GET_IF_M1(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS, STAGES) \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, -1, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, 2, NUM_THREADS,    \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, 4, NUM_THREADS,    \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, 8, NUM_THREADS,    \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, -1, NUM_THREADS,  \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, 4, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, 8, NUM_THREADS,   \
            false)

  #define COMMON_GET_IF_M234(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS,       \
                             STAGES)                                         \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, -1, NUM_THREADS,  \
            false)                                                           \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, 4, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, 8, NUM_THREADS,   \
            false)                                                           \
                                                                            \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, -1, NUM_THREADS,  \
            false)                                                           \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, 4, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, 8, NUM_THREADS,   \
            false)                                                           \
                                                                            \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, -1, NUM_THREADS,  \
            false)                                                           \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, 4, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, 8, NUM_THREADS,   \
            false)

  #define COMMON_GET_IF(W_TYPE, STAGES)              \
    COMMON_GET_IF_M1(W_TYPE, 8, 8, 256, STAGES)      \
    COMMON_GET_IF_M1(W_TYPE, 8, 4, 128, STAGES)      \
    COMMON_GET_IF_M1(W_TYPE, 4, 8, 128, STAGES)      \
    COMMON_GET_IF_M234(W_TYPE, 16, 4, 256, STAGES)   \
    COMMON_GET_IF_M234(W_TYPE, 8, 4, 128, STAGES)    \
    COMMON_GET_IF_M234(W_TYPE, 4, 8, 128, STAGES)

  #define BIGGROUP_GET_IF_M1(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS,       \
                             STAGES)                                         \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, -1, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, 8, NUM_THREADS,    \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, -1, NUM_THREADS,  \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, 8, NUM_THREADS,   \
            false)

  #define BIGGROUP_GET_IF_M234(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS,     \
                               STAGES)                                       \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, -1, NUM_THREADS,  \
            false)                                                           \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, 8, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, -1, NUM_THREADS,  \
            false)                                                           \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, 8, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, -1, NUM_THREADS,  \
            false)                                                           \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, 8, NUM_THREADS,   \
            false)

  #define BIGGROUP_GET_IF(W_TYPE, STAGES)            \
    BIGGROUP_GET_IF_M1(W_TYPE, 8, 8, 256, STAGES)    \
    BIGGROUP_GET_IF_M1(W_TYPE, 8, 4, 128, STAGES)    \
    BIGGROUP_GET_IF_M1(W_TYPE, 4, 8, 128, STAGES)    \
    BIGGROUP_GET_IF_M234(W_TYPE, 16, 4, 256, STAGES) \
    BIGGROUP_GET_IF_M234(W_TYPE, 8, 4, 128, STAGES)  \
    BIGGROUP_GET_IF_M234(W_TYPE, 4, 8, 128, STAGES)

  #define NVFP4_GET_IF_M1(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS, STAGES) \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, 1, NUM_THREADS,    \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, 1, NUM_THREADS,   \
            false)

  #define NVFP4_GET_IF_M234(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS,        \
                            STAGES)                                          \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, 1, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, 1, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, 1, NUM_THREADS,   \
            false)

  #define NVFP4_GET_IF(W_TYPE, STAGES)             \
    NVFP4_GET_IF_M1(W_TYPE, 8, 8, 256, STAGES)     \
    NVFP4_GET_IF_M1(W_TYPE, 8, 4, 128, STAGES)     \
    NVFP4_GET_IF_M1(W_TYPE, 4, 8, 128, STAGES)     \
    NVFP4_GET_IF_M234(W_TYPE, 16, 4, 256, STAGES)  \
    NVFP4_GET_IF_M234(W_TYPE, 8, 4, 128, STAGES)   \
    NVFP4_GET_IF_M234(W_TYPE, 4, 8, 128, STAGES)

  #define MXFP4_GET_IF_M1(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS, STAGES) \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, 2, NUM_THREADS,    \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)

  #define MXFP4_GET_IF_M234(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS,        \
                            STAGES)                                          \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)

  #define MXFP4_GET_IF(W_TYPE, STAGES)             \
    MXFP4_GET_IF_M1(W_TYPE, 8, 8, 256, STAGES)     \
    MXFP4_GET_IF_M1(W_TYPE, 8, 4, 128, STAGES)     \
    MXFP4_GET_IF_M1(W_TYPE, 4, 8, 128, STAGES)     \
    MXFP4_GET_IF_M234(W_TYPE, 16, 4, 256, STAGES)  \
    MXFP4_GET_IF_M234(W_TYPE, 8, 4, 128, STAGES)   \
    MXFP4_GET_IF_M234(W_TYPE, 4, 8, 128, STAGES)

  #define MXFP8_GET_IF_M1(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS, STAGES) \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, 2, NUM_THREADS,    \
            false)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)

  #define MXFP8_GET_IF_M234(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS,        \
                            STAGES)                                          \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)                                                           \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, 2, NUM_THREADS,   \
            false)

  #define MXFP8_GET_IF(W_TYPE, STAGES)             \
    MXFP8_GET_IF_M1(W_TYPE, 8, 8, 256, STAGES)     \
    MXFP8_GET_IF_M1(W_TYPE, 8, 4, 128, STAGES)     \
    MXFP8_GET_IF_M1(W_TYPE, 4, 8, 128, STAGES)     \
    MXFP8_GET_IF_M234(W_TYPE, 16, 4, 256, STAGES)  \
    MXFP8_GET_IF_M234(W_TYPE, 8, 4, 128, STAGES)   \
    MXFP8_GET_IF_M234(W_TYPE, 4, 8, 128, STAGES)

  // We currently have 4-bit models only with group_blocks == 4
  #define FZP_GET_IF_M1(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS, STAGES)   \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, 4, NUM_THREADS,   \
            true)                                                           \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, 4, NUM_THREADS,  \
            true)

  #define FZP_GET_IF_M234(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS, STAGES) \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, 4, NUM_THREADS,  \
            true)                                                           \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, 4, NUM_THREADS,  \
            true)                                                           \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, 4, NUM_THREADS,  \
            true)

  #define FZP_GET_IF(W_TYPE, STAGES)               \
    FZP_GET_IF_M1(W_TYPE, 8, 8, 256, STAGES)       \
    FZP_GET_IF_M1(W_TYPE, 8, 4, 128, STAGES)       \
    FZP_GET_IF_M1(W_TYPE, 4, 8, 128, STAGES)       \
    FZP_GET_IF_M234(W_TYPE, 16, 4, 256, STAGES)    \
    FZP_GET_IF_M234(W_TYPE, 8, 4, 128, STAGES)     \
    FZP_GET_IF_M234(W_TYPE, 4, 8, 128, STAGES)

  // We currently have 4-bit models only with group_blocks == 4
  #define ACT_GET_IF_M1(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS, STAGES)   \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, true, STAGES, 0, NUM_THREADS,   \
            false)                                                          \
    _GET_IF(W_TYPE, 1, N_BLOCKS, K_BLOCKS, false, STAGES, 0, NUM_THREADS,  \
            false)

  #define ACT_GET_IF_M234(W_TYPE, N_BLOCKS, K_BLOCKS, NUM_THREADS, STAGES) \
    _GET_IF(W_TYPE, 2, N_BLOCKS, K_BLOCKS, false, STAGES, 0, NUM_THREADS,  \
            false)                                                          \
    _GET_IF(W_TYPE, 3, N_BLOCKS, K_BLOCKS, false, STAGES, 0, NUM_THREADS,  \
            false)                                                          \
    _GET_IF(W_TYPE, 4, N_BLOCKS, K_BLOCKS, false, STAGES, 0, NUM_THREADS,  \
            false)

  #define ACT_GET_IF(W_TYPE, STAGES)               \
    ACT_GET_IF_M1(W_TYPE, 8, 8, 256, STAGES)       \
    ACT_GET_IF_M1(W_TYPE, 8, 4, 128, STAGES)       \
    ACT_GET_IF_M1(W_TYPE, 4, 8, 128, STAGES)       \
    ACT_GET_IF_M234(W_TYPE, 16, 4, 256, STAGES)    \
    ACT_GET_IF_M234(W_TYPE, 8, 4, 128, STAGES)     \
    ACT_GET_IF_M234(W_TYPE, 4, 8, 128, STAGES)

template <typename scalar_t>
MarlinFuncPtr get_marlin_kernel(const vllm::ScalarType q_type,
                                int thread_m_blocks, int thread_n_blocks,
                                int thread_k_blocks, bool m_block_size_8,
                                bool has_act_order, bool has_zp,
                                int group_blocks, int num_threads,
                                bool is_zp_float, int stages,
                                bool hybrid = false) {
  int num_bits = q_type.size_bits();
  auto kernel = cutlass_MarlinDefault;
  if (stages == pipe_stages) {
    if (false) {
    }
    COMMON_GET_IF(vllm::kU4, pipe_stages)
    COMMON_GET_IF(vllm::kU8, pipe_stages)
    COMMON_GET_IF(vllm::kU4B8, pipe_stages)
    COMMON_GET_IF(vllm::kU8B128, pipe_stages)

    NVFP4_GET_IF(vllm::kFE2M1f, pipe_stages)

    BIGGROUP_GET_IF(vllm::kFE4M3fn, pipe_stages)

    ACT_GET_IF(vllm::kU4B8, pipe_stages)
    ACT_GET_IF(vllm::kU8B128, pipe_stages)
  }

  if constexpr (std::is_same<scalar_t, half>::value) {
    if (stages == pipe_stages) {
      if (false) {
      }
      FZP_GET_IF(vllm::kU4, pipe_stages)
    }
  }
  if constexpr (std::is_same<scalar_t, nv_bfloat16>::value) {
    if (stages == pipe_stages) {
      if (false) {
      }
      MXFP8_GET_IF(vllm::kFE4M3fn, pipe_stages)
      MXFP4_GET_IF(vllm::kFE2M1f, pipe_stages)
    }
  }

  return kernel;
}

template <typename scalar_t>
exec_config_t determine_exec_config(const vllm::ScalarType& q_type, int prob_m,
                                    int prob_n, int prob_k, int thread_m_blocks,
                                    bool m_block_size_8, int num_bits,
                                    int group_size, bool has_act_order,
                                    bool is_k_full, bool has_zp,
                                    bool is_zp_float, int stages,
                                    int max_shared_mem, int major_capability,
                                    int minor_capability, int sms) {
  exec_config_t exec_cfg = exec_config_t{1, thread_config_t{-1, -1, -1}};
  bool full_sm80 =
      marlin_prefers_full_sm80(major_capability, minor_capability, sms);
  bool heavy_batch = full_sm80 && prob_m >= 128;
  thread_config_t const* thread_configs =
      prob_m > 16
          ? (heavy_batch ? full_sm80_heavy_batch_thread_configs
             : (full_sm80 ? full_sm80_large_batch_thread_configs
                          : large_batch_thread_configs))
          : (full_sm80 ? full_sm80_small_batch_thread_configs
                       : small_batch_thread_configs);
  int thread_configs_size =
      prob_m > 16
          ? (heavy_batch
                 ? static_cast<int>(sizeof(full_sm80_heavy_batch_thread_configs) /
                                    sizeof(thread_config_t))
             : (full_sm80
                    ? static_cast<int>(sizeof(full_sm80_large_batch_thread_configs) /
                                       sizeof(thread_config_t))
                    : static_cast<int>(sizeof(large_batch_thread_configs) /
                                       sizeof(thread_config_t))))
          : (full_sm80
                 ? static_cast<int>(sizeof(full_sm80_small_batch_thread_configs) /
                                    sizeof(thread_config_t))
                 : static_cast<int>(sizeof(small_batch_thread_configs) /
                                    sizeof(thread_config_t)));

  for (int i = 0; i < thread_configs_size; i++) {
    thread_config_t th_config = thread_configs[i];

    if (!is_valid_config(th_config, thread_m_blocks, prob_m, prob_n, prob_k,
                         num_bits, group_size, has_act_order, is_k_full, has_zp,
                         is_zp_float, stages, max_shared_mem)) {
      continue;
    }

    int cache_size = get_kernel_cache_size(
        th_config, thread_m_blocks, prob_m, prob_n, prob_k, num_bits,
        group_size, has_act_order, is_k_full, has_zp, is_zp_float, stages);

    int group_blocks = 0;
    if (!has_act_order) {
      group_blocks = group_size == -1 ? -1 : group_size / 16;
    }

    auto kernel = get_marlin_kernel<scalar_t>(
        q_type, thread_m_blocks, th_config.thread_n / 16,
        th_config.thread_k / 16, m_block_size_8, has_act_order, has_zp,
        group_blocks, th_config.num_threads, is_zp_float, stages);

    if (kernel == cutlass_MarlinDefault) continue;

    // int m_tiles = div_ceil(prob_m, thread_m_blocks * 16);
    // int n_tiles = prob_n / th_config.thread_n;
    // int k_tiles = prob_k / th_config.thread_k;

    return {1, th_config};
  }

  return exec_cfg;
}

// Small-grid narrow-tile override (vllm-project/vllm#24722).
//
// #5216 switched to {thread_k=128, thread_n=64, threads=128} whenever the
// auto-selected tile left fewer than four output tiles per SM. That rule only
// counted output tiles: it ignored K and the 256-thread tile it replaced. On
// 128-SM Ada parts N=4096 sits exactly on the boundary, so every large-K
// down projection took the narrow tile even though the wide tile already had
// enough split-K work per SM; those calls lost 1.1-1.35x. Parts with more SMs
// keep #5216's choice: on the 170-SM RTX 5090 the narrow tile measured faster
// for every 16-row shape in #5216's table, including the large-K ones.
constexpr int MARLIN_NARROW_SMALL_GRID_MAX_SMS = 128;
constexpr int MARLIN_SMALL_GRID_MAX_SHORT_K = 4096;
constexpr int MARLIN_SMALL_GRID_THREAD_K = 128;
constexpr int MARLIN_SMALL_GRID_THREAD_N = 64;
constexpr int MARLIN_SMALL_GRID_THREADS = 128;

bool marlin_prefers_narrow_small_grid(int prob_m_split, int prob_n, int prob_k,
                                      const thread_config_t& wide,
                                      int thread_m_blocks, int sms) {
  const int m_tiles = div_ceil(prob_m_split, thread_m_blocks * 16);
  const int wide_tiles = m_tiles * (prob_n / wide.thread_n);
  if (wide_tiles * 4 > sms) {
    return false;
  }
  if (sms > MARLIN_NARROW_SMALL_GRID_MAX_SMS) {
    return true;
  }
  const int narrow_tiles = m_tiles * (prob_n / MARLIN_SMALL_GRID_THREAD_N);
  const int narrow_k_tiles = div_ceil(prob_k, MARLIN_SMALL_GRID_THREAD_K);
  const int narrow_blocks_per_tile =
      narrow_tiles > 0 ? min(narrow_k_tiles, sms / narrow_tiles) : 0;
  // Without a K split the narrow tile is one 128-thread block per output
  // tile against the wide tile's 256 threads; keep the wide tile.
  if (narrow_blocks_per_tile < 2) {
    return false;
  }
  if (thread_m_blocks > 1) {
    return true;
  }
  // A 16-row wide tile keeps its per-FLOP advantage at long K. The narrow
  // tile is only used for short K or when it still splits K at least four
  // ways (the k/v projection shapes #5216 targeted).
  return prob_k <= MARLIN_SMALL_GRID_MAX_SHORT_K ||
         narrow_blocks_per_tile >= 4;
}

template <typename scalar_t>
void marlin_mm(const void* A, const void* B, void* C, void* C_tmp, void* b_bias,
               void* s, void* s2, void* zp, void* g_idx, void* perm,
               void* a_tmp, int prob_m, int prob_n, int prob_k, int lda,
               void* workspace, vllm::ScalarType const& q_type, bool has_bias,
               bool has_act_order, bool is_k_full, bool has_zp, int num_groups,
               int group_size, int dev, cudaStream_t stream, int thread_k_init,
               int thread_n_init, int num_threads_init, int sms,
               bool use_atomic_add, bool use_fp32_reduce, bool is_zp_float,
               int bias_logical_n, bool bias_is_fp32) {
  if (has_zp) {
    TORCH_CHECK(
        q_type == vllm::kU4 || q_type == vllm::kU8,
        "q_type must be u4 or u8 when has_zp = True. Got = ", q_type.str());
  } else {
    TORCH_CHECK(
        q_type == vllm::kU4B8 || q_type == vllm::kU8B128 ||
            q_type == vllm::kFE4M3fn || q_type == vllm::kFE2M1f,
        "q_type must be uint4b8, uint8b128, float8_e4m3fn or float4_e2m1f when "
        "has_zp = False. Got = ",
        q_type.str());
  }

  TORCH_CHECK(prob_m > 0 && prob_n > 0 && prob_k > 0, "Invalid MNK = [", prob_m,
              ", ", prob_n, ", ", prob_k, "]");

  int group_blocks = 0;
  if (has_act_order) {
    if (is_k_full) {
      TORCH_CHECK(group_size != -1);
      group_blocks = group_size / 16;
      TORCH_CHECK(prob_k % group_blocks == 0, "prob_k = ", prob_k,
                  " is not divisible by group_blocks = ", group_blocks);
    } else {
      TORCH_CHECK(group_size == 0);
      group_blocks = 0;
    }
  } else {
    if (group_size == -1) {
      group_blocks = -1;
    } else {
      group_blocks = group_size / 16;
      TORCH_CHECK(prob_k % group_blocks == 0, "prob_k = ", prob_k,
                  " is not divisible by group_blocks = ", group_blocks);
    }
  }

  int num_bits = q_type.size_bits();
  const int4* A_ptr = (const int4*)A;
  const int4* B_ptr = (const int4*)B;
  int4* C_ptr = (int4*)C;
  int4* C_tmp_ptr = (int4*)C_tmp;
  const int4* bias_ptr = (const int4*)b_bias;
  const int4* s_ptr = (const int4*)s;
  const float* s2_ptr = (const float*)s2;
  const int4* zp_ptr = (const int4*)zp;
  const int* g_idx_ptr = (const int*)g_idx;
  const int* perm_ptr = (const int*)perm;
  int4* a_tmp_ptr = (int4*)a_tmp;

  int* locks = (int*)workspace;

  const bool permute_a = has_act_order;
  if (has_act_order) {
    // If we have a full K, then we can run the non-act-order version of Marlin
    // (since the weight rows are reordered by increasing group ids, and by
    // having a full K, we have full original groups)
    if (is_k_full) has_act_order = false;
  }

  marlin_device_info_t device_info = get_marlin_device_info(dev);
  int max_shared_mem = device_info.max_shared_mem;
  TORCH_CHECK(max_shared_mem > 0);

  int major_capability = device_info.major_capability;
  int minor_capability = device_info.minor_capability;
  TORCH_CHECK(major_capability >= 8,
              "marlin kernel only supports Ampere or newer GPUs.");

  int stages = pipe_stages;

  int max_par = 16;
  if (prob_n <= 4096) max_par = 16 * 8;
  int max_shared_mem_new = max_shared_mem;
  int rest_m = prob_m;
  // Ada's narrow AWQ projections have too few independent output tiles for
  // the default 64-row tile. Avoid long chains of ordered FP32 reductions.
  const bool narrow_fp32_awq =
      narrow_splitk_arch(device_info) &&
      q_type == vllm::kU4 && !has_act_order && !is_zp_float &&
      group_size == 128 && use_fp32_reduce && !use_atomic_add &&
      thread_k_init == -1 && thread_n_init == -1 &&
      prob_m <= 128 && prob_n <= 2048 && prob_n % 128 == 0 &&
      prob_k >= 2048 && prob_k <= 8192;
  // Exact 16-row multiples can use smaller M tiles in one launch. Keep the
  // normal tile selection for row tails rather than adding remainder launches.
  const bool narrow_small_m_tiles = narrow_fp32_awq && prob_m % 16 == 0;
  int max_thread_m_blocks = narrow_small_m_tiles ? 1 : 4;
  bool full_sm80 =
      marlin_prefers_full_sm80(major_capability, minor_capability, sms);
  bool disable_full_sm80_exact_split = false;
  while (rest_m) {
    int thread_k = thread_k_init;
    int thread_n = thread_n_init;
    bool manual_override = thread_k != -1 && thread_n != -1;
    int attempt_thread_m_blocks = max_thread_m_blocks;
    bool force_exact_split = false;
    // On the local 124-SM sm_80 boards, a few exact-M shapes consistently beat
    // the generic split path when we keep all M tiles in one launch. This
    // avoids tiny remainder launches such as 128+32.
    if (!manual_override && full_sm80 && !disable_full_sm80_exact_split) {
      int exact_thread_m_blocks = marlin_full_sm80_exact_thread_m_blocks(rest_m);
      if (exact_thread_m_blocks > 0 &&
          rest_m % (exact_thread_m_blocks * 16) == 0 &&
          attempt_thread_m_blocks > exact_thread_m_blocks) {
        attempt_thread_m_blocks = exact_thread_m_blocks;
        force_exact_split = true;
      }
    }

    int par_count = rest_m / (attempt_thread_m_blocks * 16);
    if (par_count > max_par) par_count = max_par;
    if (permute_a) {
      // The bounded permutation scratch holds one launch's rows.  The only
      // exact-split overrides are 96 and 160 rows, below this cap.
      const int64_t max_permute_rows = marlin::marlin_max_permute_rows(prob_n);
      const int cap_par =
          static_cast<int>(max_permute_rows) /
          (attempt_thread_m_blocks * 16);
      if (cap_par > 0 && par_count > cap_par) par_count = cap_par;
    }
    int prob_m_split =
        par_count > 0 ? (par_count * (attempt_thread_m_blocks * 16)) : rest_m;
    if (force_exact_split) prob_m_split = rest_m;

    int thread_m_blocks =
        min(div_ceil(prob_m_split, 16), attempt_thread_m_blocks);
    int m_block_size_8 = prob_m_split <= 8;

    // Set thread config
    exec_config_t exec_cfg;
    thread_config_t thread_tfg;
    if (narrow_small_m_tiles) {
      exec_cfg = exec_config_t{1, thread_config_t{128, 128, 256}};
      thread_tfg = exec_cfg.tb_cfg;
    } else if (thread_k != -1 && thread_n != -1) {
      thread_tfg =
          thread_config_t{thread_k, thread_n,
                          num_threads_init != -1 ? num_threads_init
                                                 : default_threads};
      exec_cfg = exec_config_t{1, thread_tfg};
      TORCH_CHECK(prob_n % thread_n == 0, "prob_n = ", prob_n,
                  " is not divisible by thread_n = ", thread_n);
      TORCH_CHECK(prob_k % thread_k == 0, "prob_k = ", prob_k,
                  " is not divisible by thread_k = ", thread_k);
    } else {
      // Auto config
      exec_cfg = determine_exec_config<scalar_t>(
          q_type, prob_m_split, prob_n, prob_k, thread_m_blocks, m_block_size_8,
          num_bits, group_size, has_act_order, is_k_full, has_zp, is_zp_float,
          stages, max_shared_mem, major_capability, minor_capability, sms);
      thread_tfg = exec_cfg.tb_cfg;
      // Small grids: when the chosen tile leaves fewer than four output tiles
      // per SM, most SMs would split K for the same few tiles and then queue
      // on their reduction locks. Narrow 128x64 tiles double the output
      // parallelism instead (vllm-project/vllm#24722), but only while their
      // K split and warp count stay worthwhile (#5281). The full-SM sm_80
      // tables and Ada's narrow FP32 AWQ schedule are tuned separately and
      // keep their own choice.
      if (thread_tfg.thread_k != -1 && !full_sm80 && !narrow_fp32_awq &&
          marlin_prefers_narrow_small_grid(prob_m_split, prob_n, prob_k,
                                           thread_tfg, thread_m_blocks, sms)) {
        const thread_config_t small_grid_cfg{
            MARLIN_SMALL_GRID_THREAD_K, MARLIN_SMALL_GRID_THREAD_N,
            MARLIN_SMALL_GRID_THREADS};
        if (is_valid_config(small_grid_cfg, thread_m_blocks, prob_m_split,
                            prob_n, prob_k, num_bits, group_size,
                            has_act_order, is_k_full, has_zp, is_zp_float,
                            stages, max_shared_mem) &&
            get_marlin_kernel<scalar_t>(
                q_type, thread_m_blocks, small_grid_cfg.thread_n / 16,
                small_grid_cfg.thread_k / 16, m_block_size_8, has_act_order,
                has_zp, group_blocks, small_grid_cfg.num_threads, is_zp_float,
                stages) != cutlass_MarlinDefault) {
          thread_tfg = small_grid_cfg;
          exec_cfg = exec_config_t{1, thread_tfg};
        }
      }
      if (thread_tfg.thread_k == -1 && force_exact_split) {
        disable_full_sm80_exact_split = true;
        max_thread_m_blocks = 4;
        continue;
      }
      if (thread_tfg.thread_k == -1 && attempt_thread_m_blocks > 1) {
        max_thread_m_blocks = attempt_thread_m_blocks - 1;
        continue;
      }
    }

    int num_threads = thread_tfg.num_threads;
    thread_k = thread_tfg.thread_k;
    thread_n = thread_tfg.thread_n;
    int blocks = sms * exec_cfg.blocks_per_sm;
    if (exec_cfg.blocks_per_sm > 1)
      max_shared_mem_new =
          max_shared_mem / exec_cfg.blocks_per_sm -
          MARLIN_MULTI_BLOCK_SHARED_MEM_GUARD_BYTES;

    int thread_k_blocks = thread_k / 16;
    int thread_n_blocks = thread_n / 16;

    // Keep FP32 reduction, with longer K stripes and fewer lock waiters.
    if (narrow_fp32_awq) {
      const int tile_m = m_block_size_8 ? 8 : 16 * thread_m_blocks;
      const int output_tiles = std::max(1, prob_m_split / tile_m) *
                               (prob_n / thread_n);
      const int max_splits = (thread_m_blocks >= 2 && prob_k >= 4096) ? 8 : 4;
      blocks = std::min(blocks, output_tiles * max_splits);
    }

    TORCH_CHECK(
        is_valid_config(thread_tfg, thread_m_blocks, prob_m_split, prob_n,
                        prob_k, num_bits, group_size, has_act_order, is_k_full,
                        has_zp, is_zp_float, stages, max_shared_mem_new),
        "Invalid thread config: thread_m_blocks = ", thread_m_blocks,
        ", thread_k = ", thread_tfg.thread_k,
        ", thread_n = ", thread_tfg.thread_n,
        ", num_threads = ", thread_tfg.num_threads, " for MKN = [", prob_m,
        ", ", prob_k, ", ", prob_n, "] and num_bits = ", num_bits,
        ", prob_m_split = ", prob_m_split, ", group_size = ", group_size,
        ", has_act_order = ", has_act_order, ", is_k_full = ", is_k_full,
        ", has_zp = ", has_zp, ", is_zp_float = ", is_zp_float,
        ", stages = ", stages, ", max_shared_mem_new = ", max_shared_mem_new);

    // Prefill only: the hybrid schedule runs only when the whole call (not
    // this launch's split) has at least MARLIN_HYBRID_MIN_ROWS rows and
    // this launch uses 64-row tiles. Any smaller call (decode, small batches)
    // keeps the original kernel. Keyed on the call's rows so one call never
    // mixes schedules by row count.
    const bool use_hybrid =
        prob_m >= MARLIN_HYBRID_MIN_ROWS && thread_m_blocks == 4;
    auto kernel = get_marlin_kernel<scalar_t>(
        q_type, thread_m_blocks, thread_n_blocks, thread_k_blocks,
        m_block_size_8, has_act_order, has_zp, group_blocks, num_threads,
        is_zp_float, stages, use_hybrid);

    if (kernel == cutlass_MarlinDefault) {
      TORCH_CHECK(false, "Unsupported shapes: MNK = [", prob_m, ", ", prob_n,
                  ", ", prob_k, "]", ", has_act_order = ", has_act_order,
                  ", num_groups = ", num_groups, ", group_size = ", group_size,
                  ", prob_m_split = ", prob_m_split,
                  ", thread_m_blocks = ", thread_m_blocks,
                  ", thread_n_blocks = ", thread_n_blocks,
                  ", thread_k_blocks = ", thread_k_blocks,
                  ", num_threads = ", num_threads, ", num_bits = ", num_bits);
    }

    set_marlin_max_shared_mem(kernel, dev, max_shared_mem_new);

    bool part_use_atomic_add =
        use_atomic_add && div_ceil(prob_m_split, 64) * prob_n <= 2048;

    const int4* A_launch = A_ptr;
    int lda_launch = lda;
    if (permute_a) {
      // Permute only this launch's rows into the bounded scratch buffer.
      int permute_blocks = min(sms, max(prob_m_split, 1));
      int block_rows = div_ceil(prob_m_split, permute_blocks);
      // avoid ">>>" being formatted to "> > >"
      // clang-format off
      cutlass_permute_cols_kernel<<<permute_blocks, default_threads, 0, stream>>>(
          A_ptr, perm_ptr, a_tmp_ptr, prob_m_split, prob_k, lda, block_rows);
      // clang-format on
      A_launch = a_tmp_ptr;
      lda_launch = prob_k;
    }
    // avoid ">>>" being formatted to "> > >"
    // clang-format off
    kernel<<<blocks, num_threads, max_shared_mem_new, stream>>>(
        A_launch, B_ptr, C_ptr, C_tmp_ptr, bias_ptr, s_ptr, s2_ptr, zp_ptr,
        g_idx_ptr, num_groups,
        prob_m_split, prob_n, prob_k, lda_launch, locks, has_bias, part_use_atomic_add,
        use_fp32_reduce, max_shared_mem_new, bias_logical_n, bias_is_fp32);
    // clang-format on

    A_ptr += static_cast<int64_t>(prob_m_split) * (lda / 8);
    C_ptr += static_cast<int64_t>(prob_m_split) * (prob_n / 8);
    rest_m -= prob_m_split;
  }
}

}  // namespace marlin

torch::Tensor MARLIN_GEMM_EXPORT_NAME(
    torch::Tensor& a, std::optional<torch::Tensor> c_or_none,
    torch::Tensor& b_q_weight,
    std::optional<torch::Tensor> const& b_bias_or_none, torch::Tensor& b_scales,
    std::optional<torch::Tensor> const& global_scale_or_none,
    std::optional<torch::Tensor> const& b_zeros_or_none,
    std::optional<torch::Tensor> const& g_idx_or_none,
    std::optional<torch::Tensor> const& perm_or_none, torch::Tensor& workspace,
    vllm::ScalarTypeId const& b_q_type_id, int64_t size_m, int64_t size_n,
    int64_t size_k, bool is_k_full, bool use_atomic_add, bool use_fp32_reduce,
    bool is_zp_float, std::optional<torch::Tensor> c_tmp_or_none,
    std::optional<torch::Tensor> a_tmp_or_none, int64_t thread_k_override,
    int64_t thread_n_override, int64_t num_threads_override) {
  const int kernel_size_m = marlin::checked_kernel_dim(size_m, "size_m");
  const int kernel_size_n = marlin::checked_kernel_dim(size_n, "size_n");
  const int kernel_size_k = marlin::checked_kernel_dim(size_k, "size_k");
  vllm::ScalarType const b_q_type = vllm::ScalarType::from_id(b_q_type_id);
  int pack_factor = 32 / b_q_type.size_bits();

  // Verify A
  TORCH_CHECK(a.dim() == 2, "A must be a rank-2 tensor");
  TORCH_CHECK(a.size(0) == size_m, "Shape mismatch: a.size(0) = ", a.size(0),
              ", size_m = ", size_m);
  TORCH_CHECK(a.size(1) == size_k, "Shape mismatch: a.size(1) = ", a.size(1),
              ", size_k = ", size_k);

  // Verify B
  TORCH_CHECK(b_q_weight.dim() == 2,
              "b_q_weight must be a rank-2 tensor");
  const int b_q_weight_size_0 =
      marlin::checked_kernel_dim(b_q_weight.size(0), "b_q_weight.size(0)");
  const int b_q_weight_size_1 =
      marlin::checked_kernel_dim(b_q_weight.size(1), "b_q_weight.size(1)");
  TORCH_CHECK(
      size_k % MARLIN_NAMESPACE_NAME::tile_size == 0, "size_k = ", size_k,
      " is not divisible by tile_size = ", MARLIN_NAMESPACE_NAME::tile_size);
  TORCH_CHECK((kernel_size_k / MARLIN_NAMESPACE_NAME::tile_size) ==
                  b_q_weight_size_0,
              "Shape mismatch: b_q_weight.size(0) = ", b_q_weight.size(0),
              ", size_k = ", size_k,
              ", tile_size = ", MARLIN_NAMESPACE_NAME::tile_size);
  TORCH_CHECK(
      b_q_weight.size(1) % MARLIN_NAMESPACE_NAME::tile_size == 0,
      "b_q_weight.size(1) = ", b_q_weight.size(1),
      " is not divisible by tile_size = ", MARLIN_NAMESPACE_NAME::tile_size);
  const int64_t actual_size_n_i64 = marlin::checked_scratch_mul(
      b_q_weight_size_1 / MARLIN_NAMESPACE_NAME::tile_size, pack_factor,
      "b_q_weight derived size_n");
  const int actual_size_n =
      marlin::checked_kernel_dim(actual_size_n_i64,
                                 "b_q_weight derived size_n");
  TORCH_CHECK(kernel_size_n == actual_size_n, "size_n = ", size_n,
              ", actual_size_n = ", actual_size_n);

  // Verify device and strides
  TORCH_CHECK(a.device().is_cuda(), "A is not on GPU");
  TORCH_CHECK(a.stride(1) == 1, "A.stride(1) is not 1");
  TORCH_CHECK(a.stride(0) >= 0, "A.stride(0) must be non-negative");
  const int kernel_lda =
      marlin::checked_kernel_dim(a.stride(0), "A.stride(0)");
  // We use int4 (16 bytes) to load A, so A must aligned to 16 bytes
  TORCH_CHECK(kernel_lda % 8 == 0, "A.stride(0) must divisible by 8");
  TORCH_CHECK(((uint64_t)a.data_ptr()) % 16 == 0, "A must aligned to 16 bytes");
  marlin::checked_scratch_mul(a.stride(0), a.element_size(),
                              "A.stride(0) byte size");
  if (size_m > 0 && size_k > 0) {
    const int64_t last_a_element = marlin::checked_scratch_add(
        marlin::checked_scratch_mul(size_m - 1, a.stride(0),
                                    "A byte extent"),
        size_k - 1, "A byte extent");
    marlin::checked_scratch_mul(
        marlin::checked_scratch_add(last_a_element, 1, "A byte extent"),
        a.element_size(), "A byte extent");
  }

  TORCH_CHECK(b_q_weight.device().is_cuda(), "b_q_weight is not on GPU");
  TORCH_CHECK(b_q_weight.is_contiguous(), "b_q_weight is not contiguous");

  TORCH_CHECK(b_scales.device().is_cuda(), "b_scales is not on GPU");
  TORCH_CHECK(b_scales.is_contiguous(), "b_scales is not contiguous");

  // Explicit thread tile. The default (-1, -1) keeps the shape planner.
  // ``thread_k``/``thread_n`` are the `k`/`n` sizes of one thread tile in
  // `weights`; ``num_threads`` defaults to 256 for an explicit pair.
  TORCH_CHECK((thread_k_override == -1) == (thread_n_override == -1),
              "thread_k and thread_n must be set together (got ",
              thread_k_override, ", ", thread_n_override, ")");
  TORCH_CHECK(thread_k_override >= -1 &&
                  thread_k_override <= std::numeric_limits<int>::max(),
              "thread_k is out of range: ", thread_k_override);
  TORCH_CHECK(thread_n_override >= -1 &&
                  thread_n_override <= std::numeric_limits<int>::max(),
              "thread_n is out of range: ", thread_n_override);
  TORCH_CHECK(num_threads_override >= -1 &&
                  num_threads_override <= std::numeric_limits<int>::max(),
              "num_threads is out of range: ", num_threads_override);
  TORCH_CHECK(num_threads_override == -1 ||
                  (thread_k_override != -1 && thread_n_override != -1),
              "num_threads requires an explicit thread_k and thread_n");
  int thread_k = static_cast<int>(thread_k_override);
  int thread_n = static_cast<int>(thread_n_override);
  int num_threads = static_cast<int>(num_threads_override);
  // sms: number of SMs to use for the kernel
  int sms = marlin::get_marlin_device_info(a.get_device()).sms;

  // Alloc buffers
  const c10::cuda::OptionalCUDAGuard device_guard(at::device_of(a));
  auto options = torch::TensorOptions().dtype(a.dtype()).device(a.device());
  torch::Tensor c;
  if (c_or_none.has_value()) {
    // Keep caller-owned output storage; the returned tensor aliases this c.
    c = c_or_none.value();
    TORCH_CHECK(c.device().is_cuda(), "c is not on GPU");
    TORCH_CHECK(c.device() == a.device(), "c must be on the same device as A");
    TORCH_CHECK(c.is_contiguous(), "c is not contiguous");
    TORCH_CHECK(c.scalar_type() == a.scalar_type(),
                "c must have the same dtype as A");
    TORCH_CHECK(c.size(0) == size_m, "Shape mismatch: c.size(0) = ", c.size(0),
                ", size_m = ", size_m);
    TORCH_CHECK(c.size(1) == size_n, "Shape mismatch: c.size(1) = ", c.size(1),
                ", size_n = ", size_n);
    TORCH_CHECK(((uint64_t)c.data_ptr()) % 16 == 0,
                "c must aligned to 16 bytes");
  } else {
    c = torch::empty({size_m, size_n}, options);
  }
  if (size_m == 0) return c;

  // Detect groupsize and act_order
  int num_groups = -1;
  int group_size = -1;

  int rank = b_scales.sizes().size();
  TORCH_CHECK(rank == 2, "b_scales rank = ", rank, " is not 2");
  TORCH_CHECK(b_scales.size(1) == size_n, "b_scales dim 1 = ", b_scales.size(1),
              " is not size_n = ", size_n);
  num_groups =
      marlin::checked_kernel_dim(b_scales.size(0), "b_scales.size(0)");

  torch::Tensor g_idx, perm;
  if (g_idx_or_none.has_value() && perm_or_none.has_value()) {
    g_idx = g_idx_or_none.value();
    perm = perm_or_none.value();

    TORCH_CHECK(g_idx.device().is_cuda(), "g_idx is not on GPU");
    TORCH_CHECK(g_idx.is_contiguous(), "g_idx is not contiguous");
    TORCH_CHECK(perm.device().is_cuda(), "perm is not on GPU");
    TORCH_CHECK(perm.is_contiguous(), "perm is not contiguous");

    // Verify g_idx and perm
    TORCH_CHECK((g_idx.size(-1) == 0 && perm.size(-1) == 0) ||
                    (g_idx.size(-1) == size_k && perm.size(-1) == size_k),
                "Unexpected g_idx.size(-1) = ", g_idx.size(-1),
                " and perm.size(-1) = ", perm.size(-1),
                ", where size_k = ", size_k);
  } else {
    g_idx = torch::empty({0}, options);
    perm = torch::empty({0}, options);
  }
  bool has_act_order = g_idx.size(-1) > 0 && perm.size(-1) > 0;

  if (has_act_order) {
    if (is_k_full) {
      TORCH_CHECK(num_groups > 1, "For act_order, num_groups must be > 1");
      TORCH_CHECK(size_k % num_groups == 0, "size_k = ", size_k,
                  ", is not divisible by num_groups = ", num_groups);
      group_size = size_k / num_groups;
    } else {
      group_size = 0;
    }

  } else {
    if (num_groups > 1) {
      TORCH_CHECK(
          size_k % num_groups == 0, "size_k = ", size_k,
          ", is not divisible by b_scales.size(0) = ", b_scales.size(0));
      group_size = size_k / num_groups;
    } else {
      group_size = -1;
    }
  }

  // Use the same checked capacities for internal allocations and for caller
  // supplied scratch.  The latter is checked below even when the corresponding
  // path is disabled, so malformed buffers cannot be silently accepted.
  auto scratch_sizes = marlin::marlin_scratch_sizes_checked(
      size_m, size_k, size_n, sms, MARLIN_NAMESPACE_NAME::max_thread_n,
      use_fp32_reduce, has_act_order);
  const int64_t required_c_tmp = std::get<0>(scratch_sizes);
  const int64_t required_a_tmp = std::get<1>(scratch_sizes);
  marlin::checked_scratch_mul(required_c_tmp, sizeof(float),
                              "c_tmp byte capacity");
  marlin::checked_scratch_mul(required_a_tmp, a.element_size(),
                              "a_tmp byte capacity");
  auto options_fp32 =
      torch::TensorOptions().dtype(at::kFloat).device(a.device());

  torch::Tensor c_tmp;
  if (c_tmp_or_none.has_value()) {
    c_tmp = c_tmp_or_none.value();
  } else if (use_fp32_reduce) {
    c_tmp = torch::empty({required_c_tmp}, options_fp32);
  } else {
    c_tmp = torch::empty({0}, options_fp32);
  }

  torch::Tensor a_tmp;
  if (a_tmp_or_none.has_value()) {
    a_tmp = a_tmp_or_none.value();
  } else if (has_act_order) {
    a_tmp = torch::empty({required_a_tmp}, options);
  } else {
    a_tmp = torch::empty({0}, options);
  }

  auto check_scratch = [&](torch::Tensor const& scratch,
                           const char* scratch_name, at::ScalarType dtype,
                           int64_t required_elements) {
    TORCH_CHECK(scratch.defined(), scratch_name, " must be defined");
    TORCH_CHECK(scratch.device().is_cuda(), scratch_name, " is not on GPU");
    TORCH_CHECK(scratch.device() == a.device(), scratch_name,
                " must be on the same device as A");
    TORCH_CHECK(scratch.scalar_type() == dtype, scratch_name,
                " has dtype ", scratch.scalar_type(), ", expected ", dtype);
    TORCH_CHECK(scratch.is_contiguous(), scratch_name,
                " must be contiguous");
    TORCH_CHECK(scratch.numel() >= required_elements, scratch_name,
                ".numel = ", scratch.numel(), " is below required capacity ",
                required_elements);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(scratch.data_ptr()) % 16) == 0,
                scratch_name, " must be aligned to 16 bytes");
    // Validate the byte count even when no kernel currently consumes this
    // buffer.  This keeps all capacity and pointer arithmetic checked.
    marlin::checked_scratch_mul(scratch.numel(), scratch.element_size(),
                                scratch_name);
  };

  auto check_no_alias = [&](torch::Tensor const& scratch,
                            const char* scratch_name,
                            torch::Tensor const& other,
                            const char* other_name) {
    if (other.defined()) {
      TORCH_CHECK(!scratch.is_alias_of(other), scratch_name,
                  " must not alias ", other_name);
    }
  };

  auto check_scratch_aliases = [&](torch::Tensor const& scratch,
                                   const char* scratch_name,
                                   bool check_c_tmp, bool check_a_tmp) {
    check_no_alias(scratch, scratch_name, a, "a");
    check_no_alias(scratch, scratch_name, c, "c");
    check_no_alias(scratch, scratch_name, b_q_weight, "b_q_weight");
    check_no_alias(scratch, scratch_name, b_scales, "b_scales");
    check_no_alias(scratch, scratch_name, workspace, "workspace");
    check_no_alias(scratch, scratch_name, g_idx, "g_idx");
    check_no_alias(scratch, scratch_name, perm, "perm");
    if (check_c_tmp)
      check_no_alias(scratch, scratch_name, c_tmp, "c_tmp");
    if (check_a_tmp)
      check_no_alias(scratch, scratch_name, a_tmp, "a_tmp");
    if (b_bias_or_none.has_value())
      check_no_alias(scratch, scratch_name, b_bias_or_none.value(), "b_bias");
    if (global_scale_or_none.has_value())
      check_no_alias(scratch, scratch_name, global_scale_or_none.value(),
                     "global_scale");
    if (b_zeros_or_none.has_value())
      check_no_alias(scratch, scratch_name, b_zeros_or_none.value(),
                     "b_zeros");
    // The dispatch arguments are part of the alias contract even if only one
    // of g_idx/perm was supplied and the legacy path ignores it.
    if (g_idx_or_none.has_value())
      check_no_alias(scratch, scratch_name, g_idx_or_none.value(), "g_idx");
    if (perm_or_none.has_value())
      check_no_alias(scratch, scratch_name, perm_or_none.value(), "perm");
  };

  if (c_tmp_or_none.has_value()) {
    check_scratch(c_tmp, "c_tmp", at::kFloat, required_c_tmp);
    check_scratch_aliases(c_tmp, "c_tmp", false, true);
  }
  if (a_tmp_or_none.has_value()) {
    check_scratch(a_tmp, "a_tmp", a.scalar_type(), required_a_tmp);
    check_scratch_aliases(a_tmp, "a_tmp", true, false);
  }

  torch::Tensor global_scale;
  if (global_scale_or_none.has_value()) {
    global_scale = global_scale_or_none.value();
    TORCH_CHECK(b_q_type == vllm::kFE2M1f && group_size == 16,
                "global_scale can only be used for nvfp4 format.");
  } else {
    global_scale = torch::empty({0}, options_fp32);
    TORCH_CHECK(!(b_q_type == vllm::kFE2M1f && group_size == 16),
                "the global_scale parameter must be passed for nvfp4 format.");
  }

  bool has_bias = b_bias_or_none.has_value();
  torch::Tensor b_bias;
  if (has_bias) {
    b_bias = b_bias_or_none.value();
    TORCH_CHECK(b_bias.device().is_cuda(), "b_bias is not on GPU");
    TORCH_CHECK(b_bias.is_contiguous(), "b_bias is not contiguous");
    // The caller passes the checkpoint-order bias at its logical width. A
    // tile-padded GEMM has size_n > b_bias.size(0); the kernel permutes the
    // logical columns and supplies zero for the padded tail.
    TORCH_CHECK(b_bias.size(0) > 0 && b_bias.size(0) <= size_n,
                "b_bias.size(0) must be in (0, size_n]");
    TORCH_CHECK(b_bias.stride(0) == 1, "b_bias.stride(0) != 1");
    // The epilogue adds the bias to its FP32 accumulator before the visible
    // cast, so an FP32 operand keeps a checkpoint value the activation dtype
    // cannot hold finite. An activation-dtype operand is widened by the kernel
    // while it stages the bias, which avoids allocating and casting a temporary
    // bias vector on every forward.
    TORCH_CHECK(b_bias.scalar_type() == at::ScalarType::Float ||
                    b_bias.scalar_type() == a.scalar_type(),
                "b_bias must be float32 or the activation dtype");
  } else {
    b_bias = torch::empty({0}, options_fp32);
  }
  const int bias_logical_n = has_bias ? static_cast<int>(b_bias.size(0)) : 0;
  const bool bias_is_fp32 =
      has_bias && b_bias.scalar_type() == at::ScalarType::Float;

  torch::Tensor b_zeros;
  if (b_zeros_or_none.has_value()) {
    b_zeros = b_zeros_or_none.value();
    TORCH_CHECK(b_zeros.device().is_cuda(), "b_zeros is not on GPU");
    TORCH_CHECK(b_zeros.is_contiguous(), "b_zeros is not contiguous");
  } else {
    b_zeros = torch::empty({0}, options);
  }
  bool has_zp = b_zeros.size(-1) > 0;
  if (has_zp) {
    TORCH_CHECK(
        b_q_type == vllm::kU4 || b_q_type == vllm::kU8,
        "b_q_type must be u4 or u8 when has_zp = True. Got = ", b_q_type.str());
  } else {
    TORCH_CHECK(b_q_type == vllm::kU4B8 || b_q_type == vllm::kU8B128 ||
                    b_q_type == vllm::kFE4M3fn || b_q_type == vllm::kFE2M1f,
                "b_q_type must be uint4b8, uint8b128, float8_e4m3fn or "
                "float4_e2m1f when "
                "has_zp = False. Got = ",
                b_q_type.str());
  }

  if (has_zp && is_zp_float) {
    TORCH_CHECK(a.scalar_type() == at::ScalarType::Half,
                "Computation type must be float16 (half) when using float zero "
                "points.");
  }

  // Verify b_zeros
  if (has_zp) {
    int rank = b_zeros.sizes().size();
    TORCH_CHECK(rank == 2, "b_zeros rank = ", rank, " is not 2");
    if (is_zp_float) {
      TORCH_CHECK(b_zeros.size(1) == size_n,
                  "b_zeros dim 1 = ", b_zeros.size(1),
                  " is not size_n = ", size_n);
      TORCH_CHECK(num_groups == b_zeros.size(0),
                  "b_zeros dim 0 = ", b_zeros.size(0),
                  " is not num_groups = ", num_groups);
      TORCH_CHECK(num_groups != -1, "num_groups must be != -1");
    } else {
      TORCH_CHECK(b_zeros.size(0) == num_groups,
                  "b_zeros dim 0 = ", b_zeros.size(0),
                  " is not num_groups = ", num_groups);
      TORCH_CHECK(b_zeros.size(1) == size_n / pack_factor,
                  "b_zeros dim 1 = ", b_zeros.size(1),
                  " is not size_n / pack_factor = ", size_n / pack_factor);
    }
  }

  // Verify workspace size
  TORCH_CHECK(size_n % MARLIN_NAMESPACE_NAME::min_thread_n == 0,
              "size_n = ", size_n, ", is not divisible by min_thread_n = ",
              MARLIN_NAMESPACE_NAME::min_thread_n);

  int min_workspace_size = sms;
  TORCH_CHECK(workspace.numel() >= min_workspace_size,
              "workspace.numel = ", workspace.numel(),
              " is below min_workspace_size = ", min_workspace_size);

  int dev = a.get_device();
  TORCH_CHECK(global_scale.scalar_type() == at::ScalarType::Float,
              "scalar type of global_scale must be float");
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  // Explicit caller-owned workspaces can otherwise be returned to the caching
  // allocator before this asynchronous launch completes on a non-current
  // stream.  Recording the stream preserves their lifetime without a sync.
  if (c_or_none.has_value()) c.record_stream(stream);
  if (c_tmp_or_none.has_value()) c_tmp.record_stream(stream);
  if (a_tmp_or_none.has_value()) a_tmp.record_stream(stream);
  #if MARLIN_ENABLE_FP16
  if (a.scalar_type() == at::ScalarType::Half) {
    void* scales_ptr;
    if (b_q_type == vllm::kFE2M1f) {
      if (group_size == 16)
        scales_ptr = b_scales.data_ptr<at::Float8_e4m3fn>();
      else if (group_size == 32) {
        TORCH_CHECK(false, "float4_e2m1f with float8_e8m0fnu scales requires "
                           "bfloat16 compute (MXFP4).");
      } else
        TORCH_CHECK(false,
                    "float4_e2m1f only supports group_size == 16 (NVFP4) ",
                    "and group_size == 32 (MXFP4)");
    } else if (b_q_type == vllm::kFE4M3fn &&
               b_scales.scalar_type() == at::ScalarType::Float8_e8m0fnu) {
      TORCH_CHECK(false, "float8_e4m3fn with float8_e8m0fnu scales requires "
                         "bfloat16 compute (MXFP8).");
    } else {
      scales_ptr = b_scales.data_ptr<at::Half>();
    }

    marlin::marlin_mm<half>(
        a.data_ptr<at::Half>(), b_q_weight.data_ptr(), c.data_ptr<at::Half>(),
        c_tmp.data_ptr<float>(),
        static_cast<void*>(b_bias.data_ptr()), scales_ptr,
        global_scale.data_ptr<float>(), b_zeros.data_ptr(), g_idx.data_ptr(),
        perm.data_ptr(), a_tmp.data_ptr<at::Half>(), kernel_size_m,
        kernel_size_n, kernel_size_k, kernel_lda, workspace.data_ptr(),
        b_q_type, has_bias, has_act_order,
        is_k_full, has_zp, num_groups, group_size, dev,
        stream, thread_k, thread_n, num_threads, sms,
        use_atomic_add, use_fp32_reduce, is_zp_float, bias_logical_n,
        bias_is_fp32);
    return c;
  }
  #endif

  #if MARLIN_ENABLE_BF16
  if (a.scalar_type() == at::ScalarType::BFloat16) {
    void* scales_ptr;
    if (b_q_type == vllm::kFE2M1f) {
      if (group_size == 16)
        scales_ptr = b_scales.data_ptr<at::Float8_e4m3fn>();
      else if (group_size == 32)
        scales_ptr = b_scales.data_ptr<at::Float8_e8m0fnu>();
      else
        TORCH_CHECK(false,
                    "float4_e2m1f only supports group_size == 16 (NVFP4) ",
                    "and group_size == 32 (MXFP4)");
    } else if (b_q_type == vllm::kFE4M3fn &&
               b_scales.scalar_type() == at::ScalarType::Float8_e8m0fnu) {
      TORCH_CHECK(group_size == 32,
                  "float8_e4m3fn only supports group_size == 32 (MXFP8) when "
                  "using float8_e8m0fnu scales.");
      scales_ptr = b_scales.data_ptr<at::Float8_e8m0fnu>();
    } else {
      scales_ptr = b_scales.data_ptr<at::BFloat16>();
    }

    marlin::marlin_mm<nv_bfloat16>(
        a.data_ptr<at::BFloat16>(), b_q_weight.data_ptr(),
        c.data_ptr<at::BFloat16>(), c_tmp.data_ptr<float>(),
        static_cast<void*>(b_bias.data_ptr()), scales_ptr,
        global_scale.data_ptr<float>(), b_zeros.data_ptr(),
        g_idx.data_ptr(), perm.data_ptr(), a_tmp.data_ptr<at::BFloat16>(),
        kernel_size_m, kernel_size_n, kernel_size_k, kernel_lda,
        workspace.data_ptr(), b_q_type,
        has_bias, has_act_order, is_k_full, has_zp, num_groups, group_size, dev,
        stream, thread_k, thread_n, num_threads, sms,
        use_atomic_add, use_fp32_reduce, is_zp_float, bias_logical_n,
        bias_is_fp32);
    return c;
  }
  #endif

  #if MARLIN_ENABLE_FP16 && MARLIN_ENABLE_BF16
  TORCH_CHECK(false, "gpt_marlin_gemm only supports bfloat16 and float16");
  #elif MARLIN_ENABLE_FP16
  TORCH_CHECK(false, "gpt_marlin_gemm_fp16 only supports float16");
  #else
  TORCH_CHECK(false, "gpt_marlin_gemm_bf16 only supports bfloat16");
  #endif

  return c;
}

std::tuple<int64_t, int64_t> MARLIN_SCRATCH_SIZES_EXPORT_NAME(
    torch::Tensor& a, int64_t size_m, int64_t size_k, bool use_fp32_reduce,
    bool has_act_order, int64_t size_n) {
  TORCH_CHECK(a.device().is_cuda(), "A is not on GPU");
  marlin::checked_kernel_dim(size_m, "size_m");
  marlin::checked_kernel_dim(size_k, "size_k");
  TORCH_CHECK(size_n >= 0, "size_n must be non-negative (got ", size_n, ")");
  const auto device_info = marlin::get_marlin_device_info(a.get_device());
  auto sizes = marlin::marlin_scratch_sizes_checked(
      size_m, size_k, size_n, device_info.sms,
      MARLIN_NAMESPACE_NAME::max_thread_n,
      use_fp32_reduce, has_act_order);
  marlin::checked_scratch_mul(std::get<0>(sizes), sizeof(float),
                              "c_tmp byte capacity");
  marlin::checked_scratch_mul(std::get<1>(sizes), a.element_size(),
                              "a_tmp byte capacity");
  return sizes;
}

std::vector<int64_t> gptq_marlin_device_profile(int64_t device) {
  TORCH_CHECK(device >= 0 && device <= INT_MAX,
              "marlin device index ", device, " is out of range");
  const auto info = marlin::get_marlin_device_info(static_cast<int>(device));
  return {info.sms,
          info.max_shared_mem,
          info.major_capability,
          info.minor_capability,
          info.l2_cache_size,
          info.max_threads_per_sm,
          info.has_tensor_memory ? 1 : 0};
}

#endif
