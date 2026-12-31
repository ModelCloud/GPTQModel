// Adapted from https://github.com/HandH1998/QQQ

/*
 * Adapted from https://github.com/IST-DASLab/marlin/blob/master/marlin/marlin_cuda_kernel.cu
 * https://github.com/IST-DASLab/marlin/blob/master/marlin/marlin_cuda.cpp
 * Modified by HandH1998
 * Copyright (C) 2024 HandH1998
 * Copyright (C) Marlin.2024 Elias Frantar (elias.frantar@ist.ac.at)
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

#include <optional>
#include <algorithm>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>


constexpr int ceildiv(int a, int b) {
  return (a + b - 1) / b;
}

// Instances of `Vec` are used to organize groups of >>registers<<, as needed for instance as inputs to tensor core
// operations. Consequently, all corresponding index accesses must be compile-time constants, which is why we
// extensively use `#pragma unroll` throughout the kernel code to guarantee this.
template <typename T, int n>
struct Vec {
  T elems[n];
  __device__ T& operator[](int i) {
    return elems[i];
  }
};

using I4 = Vec<int, 4>;

// Matrix fragments for tensor core instructions; their precise layout is documented here: 
// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-integer-type
using FragA = Vec<uint32_t, 2>;
using FragB = Vec<uint32_t, 1>;
using FragC = Vec<int, 4>;
using FragS_GROUP = Vec<half2, 1>; // weight per-group quantization scales
using FragS_CHANNEL = Vec<float, 2>; // weight per-channel quantization scales or activation per-token quantization scales

// Predicated asynchronous global->shared copy; used for inputs A where we apply predication to handle batchsizes that
// are not multiples of 16.
__device__ inline void cp_async4_pred(void* smem_ptr, const void* glob_ptr, bool pred = true) {
  const int BYTES = 16;
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
    "{\n"
    "   .reg .pred p;\n"
    "   setp.ne.b32 p, %0, 0;\n"
    "   @p cp.async.cg.shared.global [%1], [%2], %3;\n"
    "}\n" :: "r"((int) pred), "r"(smem), "l"(glob_ptr), "n"(BYTES)
  );
}

// Asynchronous global->shared copy
__device__ inline void cp_async4(void* smem_ptr, const void* glob_ptr) {
  const int BYTES = 16;
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "{\n"
      "   cp.async.cg.shared.global [%0], [%1], %2;\n"
      "}\n" ::"r"(smem),
      "l"(glob_ptr), "n"(BYTES));
}

// NOTE(HandH1998): cp.async.cg only support BYTES = 16, however,
// cp.async.ca can support BYTES = 4, 8, 16;
// as s1's shape is equal to prob_m, we need set s1 to float type,
// and cp_size = 1 float, i.e., 4 BYTES
// Asynchronous global->shared copy for activation quantizaton scales s1
__device__ inline void cp_async1(void* smem_ptr, const void* glob_ptr) {
  const int BYTES = 4;
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "{\n"
      "   cp.async.ca.shared.global [%0], [%1], %2;\n"
      "}\n" ::"r"(smem),
      "l"(glob_ptr), "n"(BYTES));
}

// Async copy fence.
__device__ inline void cp_async_fence() {
  asm volatile("cp.async.commit_group;\n" ::);
}

// Wait until at most `n` async copy stages are still pending.
template <int n>
__device__ inline void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(n));
}

// m16n8k16 tensor core mma instruction with int8 inputs and int32 output/accumulation.
__device__ inline void mma(const FragA& a_frag, const FragB& frag_b, FragC& frag_c) {
  const uint32_t* a = reinterpret_cast<const uint32_t*>(&a_frag);
  const uint32_t* b = reinterpret_cast<const uint32_t*>(&frag_b);
  int* c = reinterpret_cast<int*>(&frag_c);
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.satfinite.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
    :  "r"(a[0]),  "r"(a[1]),  "r"(b[0]),
       "r"(c[0]),  "r"(c[1]),  "r"(c[2]),  "r"(c[3])
  );
}

// Instruction for loading a full 16x16 matrix fragment of operand A from shared memory, directly in tensor core layout.
__device__ inline void ldsm4(FragA& frag_a, const void* smem_ptr) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
    : "=r"(a[0]), "=r"(a[1]) : "r"(smem)
  );
}

inline __device__ half2 float2_to_half2(float2 f) {
  uint32_t res;
  // NOTE(HandH1998): h0,h1 should be uint16_t, not half
  uint16_t h0, h1;
  asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h0) : "f"(f.x));
  asm volatile("cvt.rn.f16.f32 %0, %1;\n" : "=h"(h1) : "f"(f.y));
  asm volatile("mov.b32 %0, {%1, %2};\n" : "=r"(res) : "h"(h0), "h"(h1));
  return reinterpret_cast<half2&>(res);
}

// Round once per lane and put f.x in the low 16 bits.
inline __device__ uint32_t float2_to_bf16x2(float2 f) {
  uint32_t packed;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(packed) : "f"(f.x), "f"(f.y));
  return packed;
}

inline __device__ float int32_to_float(int h) {
  float res;
  asm volatile("cvt.rn.f32.s32 %0, %1;\n" : "=f"(res) : "r"(h));
  return res;
}

inline __device__ float scale_accumulator(int accumulator, float channel_scale, float activation_scale) {
  const float acc = int32_to_float(accumulator);
  const float scaled = acc * channel_scale;
  // A finite BF16 result can survive an overflowing FP32 intermediate when
  // the activation scale is small. Keep channel-first rounding in range.
  if (isinf(scaled) && isfinite(channel_scale)) {
    return (acc * activation_scale) * channel_scale;
  }
  return scaled * activation_scale;
}

// Efficiently dequantize an int32 value into a full B-fragment of 4 int8 values for weight per channel dequant.
__device__ inline FragB dequant_per_channel(int q) {
  static constexpr int MASK = 0xf0f0f0f0;
  FragB frag_b;
  frag_b[0] = (q & MASK);
  return frag_b;
}

// Lookup-table based 3-input logical operation; explicitly used for dequantization as the compiler does not seem to
// automatically recognize it in all cases. 
template <int lut>
__device__ inline uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t res;
  asm volatile(
    "lop3.b32 %0, %1, %2, %3, %4;\n"
    : "=r"(res) : "r"(a), "r"(b), "r"(c), "n"(lut)
  );
  return res;
}

// TODO(HandH1998): optimize dequant_per_group, as it doesn't have a very good performance for now
// Efficiently dequantize an int32 value into a full B-fragment of 4 int8 values for weight per group dequant.
__device__ inline FragB dequant_per_group(int q, FragS_GROUP& frag_s, int i) {
  // convert 4 int8 to 4 half
  static constexpr uint32_t LO = 0x000f000f;
  static constexpr uint32_t HI = 0x00f000f0;
  static constexpr uint32_t EX = 0x64006400;
  // Guarantee that the `(a & b) | c` operations are LOP3s.
  uint32_t t0 = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
  uint32_t t1 = lop3<(0xf0 & 0xcc) | 0xaa>(q, HI, EX);
  // We want signed int4 outputs, hence we fuse the `-8` symmetric zero point directly into `SUB` and `ADD`.
  static constexpr uint32_t SUB = 0x64086408;
  static constexpr uint32_t MUL = 0x2c002c00;
  static constexpr uint32_t ADD = 0xd480d480;
  *reinterpret_cast<half2*>(&t0) = __hsub2(
    *reinterpret_cast<half2*>(&t0),
    *reinterpret_cast<const half2*>(&SUB)
  );
  *reinterpret_cast<half2*>(&t1) = __hfma2(
    *reinterpret_cast<half2*>(&t1),
    *reinterpret_cast<const half2*>(&MUL), *reinterpret_cast<const half2*>(&ADD)
  );

  uint16_t s = reinterpret_cast<uint16_t*>(&frag_s)[i];
  uint32_t double_s;
  // pack 2xfp16 to half2
  asm volatile("mov.b32 %0, {%1, %2};\n" : "=r"(double_s) : "h"(s), "h"(s));
  // Dequantize and convert 4 half values to uint8 values stored in each half's low byte.
  // half2(1152) biases the rounded signed values into the magic-number conversion domain.
  static constexpr uint32_t MAGIC_NUM = 0x64806480;
  *reinterpret_cast<half2*>(&t0) = __hfma2(
    *reinterpret_cast<half2*>(&t0),
    *reinterpret_cast<half2*>(&double_s), *reinterpret_cast<const half2*>(&MAGIC_NUM)
  );
  *reinterpret_cast<half2*>(&t1) = __hfma2(
    *reinterpret_cast<half2*>(&t1),
    *reinterpret_cast<half2*>(&double_s), *reinterpret_cast<const half2*>(&MAGIC_NUM)
  );
  // After adding the 1152 bias, valid INT8 values [-128, 127] map to [1024, 1279].
  // Clamp in this offset domain before extracting the low byte; otherwise out-of-range
  // values wrap around during byte packing instead of saturating like the Torch path.
  static constexpr uint32_t INT8_MIN_OFFSET = 0x64006400;  // half2(1024)
  static constexpr uint32_t INT8_MAX_OFFSET = 0x64ff64ff;  // half2(1279)
  *reinterpret_cast<half2*>(&t0) = __hmin2(
    __hmax2(*reinterpret_cast<const half2*>(&t0), *reinterpret_cast<const half2*>(&INT8_MIN_OFFSET)),
    *reinterpret_cast<const half2*>(&INT8_MAX_OFFSET)
  );
  *reinterpret_cast<half2*>(&t1) = __hmin2(
    __hmax2(*reinterpret_cast<const half2*>(&t1), *reinterpret_cast<const half2*>(&INT8_MIN_OFFSET)),
    *reinterpret_cast<const half2*>(&INT8_MAX_OFFSET)
  );
  // take out the 4 uint8 from 4 half, then convert them to 4 int8 and pack 4 int8 into 1 uint32
  FragB frag_b;
  uint32_t uint8s;
  static constexpr uint32_t MASK_0246     = 0x6420;
  static constexpr uint32_t UINT8s_TO_INT8s_MASK    = 0x80808080;
  asm volatile("prmt.b32 %0,%1,%2,%3;\n" : "=r"(uint8s) : "r"(t0), "r"(t1), "n"(MASK_0246));
  frag_b[0] = (uint8s ^ UINT8s_TO_INT8s_MASK);
  return frag_b;
}

// Wait until barrier reaches `count`, then lock for current threadblock.
__device__ inline void barrier_acquire(int* lock, int count) {
  if (threadIdx.x == 0) {
    int state = -1;
    do
      // Guarantee that subsequent writes by this threadblock will be visible globally.
      asm volatile ("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(lock));
    while (state != count);
  }
  __syncthreads();
}

// Release barrier and increment visitation count.
__device__ inline void barrier_release(int* lock, bool reset = false) {
  __syncthreads();
  if (threadIdx.x == 0) {
    if (reset) {
      lock[0] = 0;
      return;
    }
    int val = 1;
    // Make sure that all writes since acquiring this barrier are visible globally, while releasing the barrier. 
    asm volatile ("fence.acq_rel.gpu;\n");
    asm volatile ("red.relaxed.gpu.global.add.s32 [%0], %1;\n" : : "l"(lock), "r"(val)); 
  }
}


template <
  const int threads, // number of threads in a threadblock
  const int thread_m_blocks, // number of 16x16 blocks in the m dimension (batchsize) of the threadblock 
  const int thread_n_blocks, // same for n dimension (output) 
  const int thread_k_blocks, // same for k dimension (reduction)
  const int stages, // number of stages for the async global->shared fetch pipeline
  const int group_blocks = -1 // number of consecutive 16x16 blocks with a separate quantization scale
>
__global__ void cutlass_Marlin(
  const int4* __restrict__ A, // int8 input matrix of shape mxk 
  const int4* __restrict__ B, // 4bit quantized weight matrix of shape kxn 
        int4* __restrict__ C, // int32 global_reduce buffer of shape (max_par*16*4)xn , as int8 tensor core's output is int32 dtype
        int4* __restrict__ D, // fp16 or bf16 output buffer of shape mxn
  const float* __restrict__ s1, // fp32 activation per-token quantization scales of shape mx1
  const int4* __restrict__ s2, // fp32 weight per-channel quantization scales of shape 1xn 
  const int4* __restrict__ s3, // fp16 weight per-group quantization scales of shape (k/groupsize)xn, when group_blocks=-1, it should be nullptr
  int  prob_m, // batch dimension m
  int  prob_n, // output dimension n
  int  prob_k, // reduction dimension k
  int* locks, // extra global storage for barrier synchronization 
  const float* __restrict__ bias, // optional fp32 per-column bias of shape 1xn, added to the fp32 accumulator
  bool out_bf16 // write bf16 output pairs instead of fp16; the bytes are the same width
) {
  // Each threadblock processes one "stripe" of the B matrix with (roughly) the same size, which might involve multiple 
  // column "slices" (of width 16 * `thread_n_blocks`). Stripes are defined as shown in the 3x3 matrix 5 SM example: 
  //   0 1 3 
  //   0 2 3
  //   1 2 4
  // While this kind of partitioning makes things somewhat more complicated, it ensures good utilization of all SMs
  // for many kinds of shape and GPU configurations, while requiring as few slow global cross-threadblock reductions as 
  // possible.
  
  // For larger GEMMs we run multiple batchsize 64 versions in parallel for a better partitioning with less reductions
  int parallel = 1;
  if (prob_m > 16 * thread_m_blocks) {
    parallel = prob_m / (16 * thread_m_blocks);
    prob_m = 16 * thread_m_blocks;
  }

  int k_tiles = prob_k / 16 / thread_k_blocks;
  int n_tiles = prob_n / 16 / thread_n_blocks;
  int iters = ceildiv(k_tiles * n_tiles * parallel, gridDim.x);

  // Ensure that the number of tiles in each stripe is a multiple of the groupsize; this avoids an annoying special case
  // where a stripe starts in the middle of group.
  if constexpr (group_blocks != -1)
    iters = (group_blocks / thread_k_blocks) * ceildiv(iters, (group_blocks / thread_k_blocks));

  int slice_row = (iters * blockIdx.x) % k_tiles;
  int slice_col_par = (iters * blockIdx.x) / k_tiles;
  int slice_col = slice_col_par;
  int slice_iters; // number of threadblock tiles in the current slice
  int slice_count = 0; // total number of active threadblocks in the current slice
  int slice_idx; // index of threadblock in current slice; numbered bottom to top

  // We can easily implement parallel problem execution by just remapping indices and advancing global pointers
  if (slice_col_par >= n_tiles) {
    A += (slice_col_par / n_tiles) * 16 * thread_m_blocks * prob_k / 16;
    C += (slice_col_par / n_tiles) * 16 * thread_m_blocks * prob_n / 4;
    D += (slice_col_par / n_tiles) * 16 * thread_m_blocks * prob_n / 8;
    s1 += (slice_col_par / n_tiles) * 16 * thread_m_blocks;
    locks += (slice_col_par / n_tiles) * n_tiles;
    slice_col = slice_col_par % n_tiles;
  }

  // Compute all information about the current slice which is required for synchronization.
  auto init_slice = [&] () {
    slice_iters = iters * (blockIdx.x + 1) - (k_tiles * slice_col_par + slice_row);
    if (slice_iters < 0 || slice_col_par >= n_tiles * parallel)
      slice_iters = 0;
    if (slice_iters == 0)
      return;
    if (slice_row + slice_iters > k_tiles) 
      slice_iters = k_tiles - slice_row;
    slice_count = 1;
    slice_idx = 0;
    int col_first = iters * ceildiv(k_tiles * slice_col_par, iters);
    if (col_first <= k_tiles * (slice_col_par + 1)) {
      int col_off = col_first - k_tiles * slice_col_par;
      slice_count = ceildiv(k_tiles - col_off, iters);
      if (col_off > 0)
        slice_count++;
      int delta_first = iters * blockIdx.x - col_first;
      if (delta_first < 0 || (col_off == 0 && delta_first == 0))
        slice_idx = slice_count - 1;
      else {
        slice_idx = slice_count - 1 - delta_first / iters;
        if (col_off > 0)
          slice_idx--;
      }
    }
    if (slice_col == n_tiles) {
      A += 16 * thread_m_blocks * prob_k / 16;
      C += 16 * thread_m_blocks * prob_n / 4;
      D += 16 * thread_m_blocks * prob_n / 8;
      s1 += 16 * thread_m_blocks;
      locks += n_tiles;
      slice_col = 0;
    }
  };
  init_slice();

  int a_gl_stride = prob_k / 16; // stride of the A matrix in global memory
  // We typically use `constexpr` to indicate that this value is a compile-time constant
  constexpr int a_sh_stride = 16 * thread_k_blocks / 16; // stride of an A matrix tile in shared memory
  constexpr int a_gl_rd_delta_o = 16 * thread_k_blocks / 16; // delta between subsequent A tiles in global memory
  int a_gl_rd_delta_i = a_gl_stride * (threads / a_gl_rd_delta_o); // between subsequent accesses within a tile
  constexpr int a_sh_wr_delta = a_sh_stride * (threads / a_gl_rd_delta_o); // between shared memory writes
  constexpr int a_sh_rd_delta_o = 1 * ((threads / 32) / (thread_n_blocks / 4)); // between shared memory tile reads
  constexpr int a_sh_rd_delta_i = a_sh_stride * 16; // within a shared memory tile
  constexpr int a_sh_stage = a_sh_stride * (16 * thread_m_blocks); // overall size of a tile
  constexpr int a_sh_wr_iters = ceildiv(a_sh_stage, a_sh_wr_delta); // number of shared write iterations for a tile

  int b_gl_stride = 16 * prob_n / 32;
  constexpr int b_sh_stride = 32 * thread_n_blocks / 4;
  int b_gl_rd_delta_o = b_gl_stride * thread_k_blocks;
  int b_gl_rd_delta_i = b_gl_stride * (threads / b_sh_stride);
  constexpr int b_sh_wr_delta = threads;
  constexpr int b_sh_rd_delta = threads;
  constexpr int b_sh_stage = b_sh_stride * thread_k_blocks;
  constexpr int b_sh_wr_iters = b_sh_stage / b_sh_wr_delta;

  constexpr int s1_sh_stride = 16 * thread_m_blocks;

  constexpr int s2_sh_stride = 16 * thread_n_blocks / 4;

  int s3_gl_stride = prob_n / 8;
  constexpr int s3_sh_stride = 16 * thread_n_blocks / 8;
  constexpr int s3_sh_stage = s3_sh_stride;
  int s3_gl_rd_delta = s3_gl_stride;

  // Global A read index of current thread.
  int a_gl_rd = a_gl_stride * (threadIdx.x / a_gl_rd_delta_o) + (threadIdx.x % a_gl_rd_delta_o);
  a_gl_rd += a_gl_rd_delta_o * slice_row;
  // Shared write index of current thread.
  int a_sh_wr = a_sh_stride * (threadIdx.x / a_gl_rd_delta_o) + (threadIdx.x % a_gl_rd_delta_o);
  // Shared read index.
  // NOTE(HandH1998): int8 input a only need 16 threads to load 16x16 matrix
  int a_sh_rd = a_sh_stride * ((threadIdx.x % 32) % 16);
  a_sh_rd += 1 * ((threadIdx.x / 32) / (thread_n_blocks / 4));

  int b_gl_rd = b_gl_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);
  b_gl_rd += b_sh_stride * slice_col;
  b_gl_rd += b_gl_rd_delta_o * slice_row;
  int b_sh_wr = threadIdx.x;
  int b_sh_rd = threadIdx.x;

  int s1_gl_rd = threadIdx.x;
  // NOTE(HandH1998): activation scale s1 need shuffle to [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
  // for example, 0, 8 row scales serve for thread 0, 1, 2, 3. For more details, refer to mma operand A layout
  // as s1's size is not fixed, we can not shuffle before inference
  // we shuffle it when fetching s1 from global memory to shared memory, that's why s1_sh_wr is like this
  int s1_sh_wr = (threadIdx.x / 16) * 16 + (threadIdx.x % 8) * 2 + (threadIdx.x % 16) / 8;
  int s1_sh_rd = (threadIdx.x % 32) / 4;
  bool s1_sh_wr_pred = threadIdx.x < prob_m;

  int s2_gl_rd = s2_sh_stride * slice_col + threadIdx.x;
  int s2_sh_wr = threadIdx.x;
  int s2_sh_rd = 16 * ((threadIdx.x / 32) % (thread_n_blocks / 4)) + 2 * ((threadIdx.x % 32) % 4);
  bool s2_sh_wr_pred = threadIdx.x < s2_sh_stride;

  int s3_gl_rd, s3_sh_wr, s3_sh_rd;
  bool s3_sh_wr_pred;
  if constexpr (group_blocks != -1) {
    s3_gl_rd = s3_gl_stride * ((thread_k_blocks * slice_row) / group_blocks) + s3_sh_stride * slice_col + threadIdx.x;
    s3_sh_wr = threadIdx.x;
    // NOTE(HandH1998): s3_sh_rd is related to mma output C
    s3_sh_rd = 8 * ((threadIdx.x / 32) % (thread_n_blocks / 4)) + (threadIdx.x % 32) / 4;
    s3_sh_wr_pred = threadIdx.x < s3_sh_stride;
  }

  // Precompute which thread should not read memory in which iterations; this is needed if there are more threads than
  // required for a certain tilesize or when the batchsize is not a multiple of 16.
  bool a_sh_wr_pred[a_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++)
    a_sh_wr_pred[i] = a_sh_wr_delta * i + a_sh_wr < a_sh_stride * prob_m;

  // To ensure that writing and reading A tiles to/from shared memory, the latter in fragment format, is fully bank
  // conflict free, we need to use a rather fancy XOR-based layout. The key here is that neither reads nor writes of 
  // the 16-byte `int4` blocks of 8 consecutive threads involve the same shared memory banks. Further, it seems (based
  // on NSight-Compute) that each warp must also write a consecutive memory segment?
  auto transform_a = [&] (int i) {
    int row = i / a_gl_rd_delta_o;
    return a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ row;
  };
  // Since the computation of this remapping is non-trivial and, due to our main loop unrolls, all shared memory 
  // accesses are static, we simply precompute both transformed reads and writes.
  int a_sh_wr_trans[a_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++)
    a_sh_wr_trans[i] = transform_a(a_sh_wr_delta * i + a_sh_wr);
  int a_sh_rd_trans[b_sh_wr_iters][thread_m_blocks];
  #pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++) {
    #pragma unroll
    for (int j = 0; j < thread_m_blocks; j++)
      a_sh_rd_trans[i][j] = transform_a(a_sh_rd_delta_o * i + a_sh_rd_delta_i * j + a_sh_rd); 
  }

  // Since B-accesses have non-constant stride they have to be computed at runtime; we break dependicies between
  // subsequent accesses with a tile by maintining multiple pointers (we have enough registers), a tiny optimization.
  const int4* B_ptr[b_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++)
    B_ptr[i] = B + b_gl_rd_delta_i * i + b_gl_rd;

  extern __shared__ int4 sh[];
  // Shared memory storage for global fetch pipelines. 
  // NOTE(HandH1998): stages need >= 4, otherwise, sh_s1 = sh + max(stages * a_sh_stage + stages * b_sh_stage, 4 * stages * a_sh_stage)
  int4* sh_a = sh;
  int4* sh_b = sh_a + (stages * a_sh_stage);
  int4* sh_s1 = sh_b + (stages * b_sh_stage);
  int4* sh_s2 = sh_s1 + s1_sh_stride;
  int4* sh_s3 = sh_s2 + s2_sh_stride;

  // Register storage for double buffer of shared memory reads. 
  FragA frag_a[2][thread_m_blocks];
  I4 frag_b_quant[2];
  FragC frag_c[thread_m_blocks][4][2];
  FragS_GROUP frag_s3[2][4];
  FragS_CHANNEL frag_s1[thread_m_blocks];
  FragS_CHANNEL frag_s2[2][4];

  // Zero accumulators.
  auto zero_accums = [&] () {
    #pragma unroll
    for (int i = 0; i < thread_m_blocks * 4 * 2 * 4; i++)
      reinterpret_cast<int*>(frag_c)[i] = 0;
  };

  // Asynchronously fetch the next A, B and s tile from global to the next shared memory pipeline location.
  auto fetch_to_shared = [&] (int pipe, int a_off, bool pred = true) {
    if (pred) {
      int4* sh_a_stage = sh_a + a_sh_stage * pipe;
      #pragma unroll
      for (int i = 0; i < a_sh_wr_iters; i++) {
        cp_async4_pred(
          &sh_a_stage[a_sh_wr_trans[i]],
          &A[a_gl_rd_delta_i * i + a_gl_rd + a_gl_rd_delta_o * a_off],
          a_sh_wr_pred[i]
        );
      }
      int4* sh_b_stage = sh_b + b_sh_stage * pipe;
      #pragma unroll
      for (int i = 0; i < b_sh_wr_iters; i++) {
        cp_async4(&sh_b_stage[b_sh_wr_delta * i + b_sh_wr], B_ptr[i]);
        B_ptr[i] += b_gl_rd_delta_o;
      }
      // Stage the group scale in the same pipeline slot as the tile that
      // consumes it. A tile owns a stage for `stages` fetches, so its scale
      // must share that stage: fetching the scale only once per group (when
      // `thread_k_blocks < group_blocks`) would issue the next group's fetch
      // into a slot that the second tile of the current group is still
      // reading in this same pipe iteration, with no barrier in between.
      // Every tile of a group reads the same global scale row, so the row
      // pointer only advances after the last tile of the group.
      if constexpr (group_blocks != -1) {
        constexpr int s3_tiles_per_group = group_blocks / thread_k_blocks;
        int4* sh_s3_stage = sh_s3 + s3_sh_stage * pipe;
        if (s3_sh_wr_pred)
          cp_async4(&sh_s3_stage[s3_sh_wr], &s3[s3_gl_rd]);
        if (pipe % s3_tiles_per_group == s3_tiles_per_group - 1)
          s3_gl_rd += s3_gl_rd_delta;
      }
    }
    // Insert a fence even when we are winding down the pipeline to ensure that waiting is also correct at this point.
    cp_async_fence();
  };

  // Wait until the next thread tile has been loaded to shared memory.
  auto wait_for_stage = [&] () {
    // We only have `stages - 2` active fetches since we are double buffering and can only issue the next fetch when
    // it is guaranteed that the previous shared memory load is fully complete (as it may otherwise be overwritten).
    cp_async_wait<stages - 2>();
    __syncthreads();
  };

  // Load the next sub-tile from the current location in the shared memory pipe into the current register buffer.
  auto fetch_to_registers = [&] (int k, int pipe) {
    // It may seem inefficient that we reload the groups for every sub-tile; however, this does not seem to be a
    // significant bottleneck, while some theoretically better attempts have lead to bad instruction ordering by the
    // compiler and correspondingly a noticable drop in performance.
    if constexpr (group_blocks != -1) {
      int4* sh_s3_stage = sh_s3 + s3_sh_stage * pipe;
      reinterpret_cast<int4*>(&frag_s3[k % 2])[0] = sh_s3_stage[s3_sh_rd];
    }
    int4* sh_a_stage = sh_a + a_sh_stage * pipe;
    #pragma unroll
    for (int i = 0; i < thread_m_blocks; i++)
      ldsm4(frag_a[k % 2][i], &sh_a_stage[a_sh_rd_trans[k % b_sh_wr_iters][i]]);
    int4* sh_b_stage = sh_b + b_sh_stage * pipe;
    frag_b_quant[k % 2] = *reinterpret_cast<I4*>(&sh_b_stage[b_sh_rd_delta * (k % b_sh_wr_iters) + b_sh_rd]);
  };

  // Execute the actual tensor core matmul of a sub-tile. 
  auto matmul = [&] (int k) {
    // We have the m dimension as the inner loop in order to encourage overlapping dequantization and matmul operations.
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int b_quant = frag_b_quant[k % 2][j];
      // int b_quant_shift = b_quant << 4;
      FragB frag_b0, frag_b1;
      // If there are no groups, we can just scale the final output once and can avoid doing so for each weight.
      if constexpr (group_blocks != -1) {
        int b_quant_shift = b_quant >> 8;
        frag_b0 = dequant_per_group(b_quant, frag_s3[k % 2][j], 0);
        frag_b1 = dequant_per_group(b_quant_shift, frag_s3[k % 2][j], 1);
      } else {
        int b_quant_shift = b_quant << 4;
        frag_b0 = dequant_per_channel(b_quant);
        frag_b1 = dequant_per_channel(b_quant_shift);
      }
      #pragma unroll
      for (int i = 0; i < thread_m_blocks; i++) {
        mma(frag_a[k % 2][i], frag_b0, frag_c[i][j][0]);
        mma(frag_a[k % 2][i], frag_b1, frag_c[i][j][1]);
      }
    }
  };

  // Since we slice across the k dimension of a tile in order to increase the number of warps while keeping the n
  // dimension of a tile reasonable, we have multiple warps that accumulate their partial sums of the same output
  // location; which we have to reduce over in the end. We do in shared memory.
  auto thread_block_reduce = [&] () {
    // The reduction reuses `sh`, which aliases the A fetch stages, as scratch.
    // The last sub-tile load of the main loop is not followed by a barrier, so
    // wait for every warp to finish reading the A stages before overwriting
    // them.
    __syncthreads();
    constexpr int red_off = threads / b_sh_stride / 2;
    if (red_off >= 1) {
      int red_idx = threadIdx.x / b_sh_stride;
      constexpr int red_sh_stride = b_sh_stride * 4 * 2;
      constexpr int red_sh_delta = b_sh_stride; 
      int red_sh_rd = red_sh_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);

      // Parallel logarithmic shared memory reduction. We make sure to avoid any unnecessary read or write iterations,
      // e.g., for two warps we write only once by warp 1 and read only once by warp 0. 

      #pragma unroll
      for (int m_block = 0; m_block < thread_m_blocks; m_block++) {
        #pragma unroll
        for (int i = red_off; i > 0; i /= 2) {
          if (i <= red_idx && red_idx < 2 * i) {
            #pragma unroll
            for (int j = 0; j < 4 * 2; j++) {
              int red_sh_wr = red_sh_delta * j + (red_sh_rd - red_sh_stride * i);
              if (i < red_off) {
                int* c_rd = reinterpret_cast<int*>(&sh[red_sh_delta * j + red_sh_rd]);
                int* c_wr = reinterpret_cast<int*>(&sh[red_sh_wr]);
                #pragma unroll
                for (int k = 0; k < 4; k++)
                  reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + j][k] += c_rd[k] + c_wr[k];
              }
              sh[red_sh_wr] = reinterpret_cast<int4*>(&frag_c)[4 * 2 * m_block + j];
            }
          }
          __syncthreads();
        }
        if (red_idx == 0) {
          #pragma unroll
          for (int i = 0; i < 4 * 2; i++) {
            int* c_rd = reinterpret_cast<int*>(&sh[red_sh_delta * i + red_sh_rd]);
            #pragma unroll
            for (int j = 0; j < 4; j++)
              reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + i][j] += c_rd[j];
          }
        }
        __syncthreads();
      }
    }
  };

  // Since multiple threadblocks may process parts of the same column slice, we finally have to globally reduce over
  // the results. As the striped partioning minimizes the number of such reductions and our outputs are usually rather
  // small, we perform this reduction serially in L2 cache.
  // global_reduce works on INT32 elements, which are the results of INT8 GEMM.
  // This is why we need another INT32 maxtrix `C` to reduce instead of the
  // original half matrix `D`.
  auto global_reduce = [&] (bool first = false, bool last = false) {
    // We are very careful here to reduce directly in the output buffer to maximize L2 cache utilization in this step. 
    // To do this, we write out results in FP16 (but still reduce with FP32 compute).
    constexpr int active_threads = 32 * thread_n_blocks / 4;
    if (threadIdx.x < active_threads) {
      int c_gl_stride = prob_n / 4;
      int c_gl_wr_delta_o = 8 * c_gl_stride;
      int c_gl_wr_delta_i = 8 * (active_threads / 32);
      int c_gl_wr = c_gl_stride * ((threadIdx.x % 32) / 4) + 8 * (threadIdx.x / 32) + (threadIdx.x % 4) * 2;
      c_gl_wr += (4 * thread_n_blocks) * slice_col;
      constexpr int c_sh_wr_delta = active_threads * 2;
      // Keep each warp's 16-byte accesses contiguous instead of strided by 2.
      int c_sh_wr = threadIdx.x;

      int row = (threadIdx.x % 32) / 4;

      if (!first) {
        // Interestingly, doing direct global accesses here really seems to mess up the compiler and lead to slowdowns,
        // hence we also use async-copies even though these fetches are not actually asynchronous.
        #pragma unroll
        for (int i = 0; i < thread_m_blocks * 4; i++) {
          cp_async4_pred(
            &sh[c_sh_wr + c_sh_wr_delta * i],
            &C[c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2)],
            i < (thread_m_blocks - 1) * 4 || 8 * (i / 2) + row < prob_m
          );
          cp_async4_pred(
            &sh[c_sh_wr + c_sh_wr_delta * i + active_threads],
            &C[c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2) + 1],
            i < (thread_m_blocks - 1) * 4 || 8 * (i / 2) + row < prob_m
          );
        }
        cp_async_fence();
        cp_async_wait<0>();
      }

      #pragma unroll
      for (int i = 0; i < thread_m_blocks * 4; i++) {
        if (i < (thread_m_blocks - 1) * 4 || 8 * (i / 2) + row < prob_m) {
          if (!first) {
            int4 d_red1 = sh[c_sh_wr + i * c_sh_wr_delta];
            int4 d_red2 = sh[c_sh_wr + i * c_sh_wr_delta + active_threads];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
              reinterpret_cast<int*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4)] += 
                reinterpret_cast<int*>(&d_red1)[j];
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
              reinterpret_cast<int*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * (j + 4) + (i % 4)] += 
                reinterpret_cast<int*>(&d_red2)[j];
            }
          }
          if (!last) {
            int4 d1, d2;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
              reinterpret_cast<int*>(&d1)[j] = 
                reinterpret_cast<int*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4)];
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
              reinterpret_cast<int*>(&d2)[j] = 
                reinterpret_cast<int*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * (j + 4) + (i % 4)];
            }
            C[c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2)] = d1;
            C[c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2) + 1] = d2;
          }
        }
      }
    }
  };

  // Write out the reduce final result in the correct layout. We only actually reshuffle matrix fragments in this step,
  // the reduction above is performed in fragment layout. 
  auto write_result = [&] () {
    int d_gl_stride = prob_n / 8;
    constexpr int d_sh_stride = 2 * thread_n_blocks + 1;
    int d_gl_wr_delta = d_gl_stride * (threads / (2 * thread_n_blocks));
    constexpr int d_sh_rd_delta = d_sh_stride * (threads / (2 * thread_n_blocks));

    int d_gl_wr = d_gl_stride * (threadIdx.x / (2 * thread_n_blocks)) + (threadIdx.x % (2 * thread_n_blocks));
    d_gl_wr += (2 * thread_n_blocks) * slice_col;
    int d_sh_wr = (4 * d_sh_stride) * ((threadIdx.x % 32) / 4) + (threadIdx.x % 32) % 4;
    d_sh_wr += 32 * (threadIdx.x / 32);
    int d_sh_rd = d_sh_stride * (threadIdx.x / (2 * thread_n_blocks)) + (threadIdx.x % (2 * thread_n_blocks));
    int d_bias_rd = 2 * d_sh_rd - (threadIdx.x % (2 * thread_n_blocks));

    int d_gl_wr_end = d_gl_stride * prob_m;

    // The bias is added to the complete fp32 reduction, before the single
    // output cast (#5725). Rounding the partial sum to fp16 first turns a
    // finite biased result into inf whenever the pre-bias sum exceeds 65504,
    // and double-rounds every other row. With a bias the shared reorder
    // buffer therefore holds fp32, i.e. twice the bytes of the fp16 layout,
    // and the final write adds the bias and performs the only rounding.
    const bool with_bias = bias != nullptr;

    // We first reorder in shared memory to guarantee the most efficient final global write patterns
    auto write = [&] (int idx, int bias_idx, int c0, int c1, float a_s, FragS_CHANNEL& w_s) {
      float2 deq_res;
      deq_res.x = scale_accumulator(c0, w_s[0], a_s);
      deq_res.y = scale_accumulator(c1, w_s[1], a_s);
      if (with_bias) {
        // Each 8-column output group is staged as fp32 in two 16-byte halves
        // split by d_sh_stride slots: low half at row * 2 * d_sh_stride + col,
        // high half one d_sh_stride later. Consecutive threads then read
        // consecutive 16-byte slots and write distinct 8-byte pairs, keeping
        // both the float2 stores and float4 loads free of bank conflicts.
        ((float2*) sh)[bias_idx] = deq_res;
      } else if (out_bf16) {
        ((uint32_t*) sh)[idx] = float2_to_bf16x2(deq_res);
      } else {
        ((half2*) sh)[idx] = float2_to_half2(deq_res);
      }
    };

    if (threadIdx.x / 32 < thread_n_blocks / 4) {
      const int bias_lane = threadIdx.x % 32;
      const int bias_p = bias_lane % 4;
      const int bias_lane_off = (bias_p & 1) + (bias_p & 2) * d_sh_stride;
      int bias_base = 4 * d_sh_stride * (bias_lane / 4) + 16 * (threadIdx.x / 32) + bias_lane_off;
      #pragma unroll
      for (int i = 0; i < thread_m_blocks; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int wr = d_sh_wr + 8 * j;
          int bias_a = bias_base + 4 * j;
          int bias_b = bias_a + 32 * d_sh_stride;
          write(wr + (4 * d_sh_stride) * 0 + 0, bias_a, frag_c[i][j][0][0], frag_c[i][j][0][1], frag_s1[i][0], frag_s2[j / 2][2 * (j % 2) + 0]);
          write(wr + (4 * d_sh_stride) * 8 + 0, bias_b, frag_c[i][j][0][2], frag_c[i][j][0][3], frag_s1[i][1], frag_s2[j / 2][2 * (j % 2) + 0]);
          write(wr + (4 * d_sh_stride) * 0 + 4, bias_a + 2, frag_c[i][j][1][0], frag_c[i][j][1][1], frag_s1[i][0], frag_s2[j / 2][2 * (j % 2) + 1]);
          write(wr + (4 * d_sh_stride) * 8 + 4, bias_b + 2, frag_c[i][j][1][2], frag_c[i][j][1][3], frag_s1[i][1], frag_s2[j / 2][2 * (j % 2) + 1]);
        }
        d_sh_wr += 16 * (4 * d_sh_stride);
        bias_base += 64 * d_sh_stride;
      }
    }
    __syncthreads();

    // The column group is invariant across the strided row walk because
    // `d_gl_wr_delta` is a whole number of rows.
    const int d_bias_col = with_bias ? (d_gl_wr % d_gl_stride) * 8 : 0;

    #pragma unroll
    for (int i = 0; i < ceildiv(16 * thread_m_blocks, threads / (2 * thread_n_blocks)); i++) {
      if (d_gl_wr < d_gl_wr_end) {
        if (with_bias) {
          // Eight adjacent output columns were staged as fp32 by `write`; add
          // the bias here, where the column index is known, and round once.
          const float4* staged = reinterpret_cast<const float4*>(sh);
          float4 lo = staged[d_bias_rd];
          int4 out;
          float2 pair = make_float2(lo.x + bias[d_bias_col + 0], lo.y + bias[d_bias_col + 1]);
          if (out_bf16) {
            out.x = float2_to_bf16x2(pair);
          } else {
            half2 h = float2_to_half2(pair);
            out.x = *reinterpret_cast<uint32_t*>(&h);
          }
          pair = make_float2(lo.z + bias[d_bias_col + 2], lo.w + bias[d_bias_col + 3]);
          if (out_bf16) {
            out.y = float2_to_bf16x2(pair);
          } else {
            half2 h = float2_to_half2(pair);
            out.y = *reinterpret_cast<uint32_t*>(&h);
          }
          float4 hi = staged[d_bias_rd + d_sh_stride];
          pair = make_float2(hi.x + bias[d_bias_col + 4], hi.y + bias[d_bias_col + 5]);
          if (out_bf16) {
            out.z = float2_to_bf16x2(pair);
          } else {
            half2 h = float2_to_half2(pair);
            out.z = *reinterpret_cast<uint32_t*>(&h);
          }
          pair = make_float2(hi.z + bias[d_bias_col + 6], hi.w + bias[d_bias_col + 7]);
          if (out_bf16) {
            out.w = float2_to_bf16x2(pair);
          } else {
            half2 h = float2_to_half2(pair);
            out.w = *reinterpret_cast<uint32_t*>(&h);
          }
          D[d_gl_wr] = out;
          d_bias_rd += 2 * d_sh_rd_delta;
        } else {
          D[d_gl_wr] = sh[d_sh_rd];
        }
        d_gl_wr += d_gl_wr_delta;
        d_sh_rd += d_sh_rd_delta;
      }
    }
  };

  // Start global fetch and register load pipelines. 
  auto start_pipes = [&] () {
    #pragma unroll
    for (int i = 0; i < stages - 1; i++)
      fetch_to_shared(i, i, i < slice_iters);
    zero_accums();
    wait_for_stage();
    fetch_to_registers(0, 0);
    a_gl_rd += a_gl_rd_delta_o * (stages - 1);
  };
  start_pipes();

  // Main loop.
  while (slice_iters) {
    // We unroll over both the global fetch and the register load pipeline to ensure all shared memory accesses are
    // static. Note that both pipelines have even length meaning that the next iteration will always start at index 0.
    #pragma unroll
    for (int pipe = 0; pipe < stages;) {
      #pragma unroll
      for (int k = 0; k < b_sh_wr_iters; k++) {
        fetch_to_registers(k + 1, pipe % stages);
        if (k == b_sh_wr_iters - 2) {
          fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages);
          pipe++;
          wait_for_stage();
        }
        matmul(k);
      }
      slice_iters--;
      if (slice_iters == 0)
        break;
    }
    a_gl_rd += a_gl_rd_delta_o * stages;

    // Process results and, if necessary, proceed to the next column slice. While this pattern may not be the most
    // readable, other ways of writing the loop seemed to noticeably worse performance after compliation.
    if (slice_iters == 0) {
      cp_async_wait<0>();
      bool last = slice_idx == slice_count - 1;
      // For per-column scales, we only fetch them here in the final step before write-out
      if (last) {
        if (s1_sh_wr_pred) {
          // Store s1 as contiguous fp32 values; the old int4-stride layout
          // hit each bank four times per warp.
          cp_async1(reinterpret_cast<float*>(sh_s1) + s1_sh_wr, &s1[s1_gl_rd]);
        }
        if (s2_sh_wr_pred) {
          cp_async4(&sh_s2[s2_sh_wr], &s2[s2_gl_rd]);
        }
        cp_async_fence();
      }
      thread_block_reduce();
      if (last) {
        cp_async_wait<0>();
        __syncthreads();
        if (threadIdx.x / 32 < thread_n_blocks / 4) {
          const float* sh_s1_f = reinterpret_cast<const float*>(sh_s1);
          #pragma unroll
          for (int i = 0; i < thread_m_blocks; i++) {
            frag_s1[i][0] = sh_s1_f[16 * i + 2 * s1_sh_rd];
            frag_s1[i][1] = sh_s1_f[16 * i + 2 * s1_sh_rd + 1];
          }
          reinterpret_cast<int4*>(&frag_s2)[0] = sh_s2[s2_sh_rd + 0];
          reinterpret_cast<int4*>(&frag_s2)[1] = sh_s2[s2_sh_rd + 1];
          reinterpret_cast<int4*>(&frag_s2)[2] = sh_s2[s2_sh_rd + 8];
          reinterpret_cast<int4*>(&frag_s2)[3] = sh_s2[s2_sh_rd + 9];
        }
      }
      if (slice_count > 1) { // only globally reduce if there is more than one block in a slice
        barrier_acquire(&locks[slice_col], slice_idx);
        global_reduce(slice_idx == 0, last);
        barrier_release(&locks[slice_col], last);
      }
      if (last) // only the last block in a slice actually writes the result
        write_result();
      slice_row = 0;
      slice_col_par++;
      slice_col++;
      init_slice();
      if (slice_iters) {
        a_gl_rd = a_gl_stride * (threadIdx.x / a_gl_rd_delta_o) + (threadIdx.x % a_gl_rd_delta_o);
        #pragma unroll
        for (int i = 0; i < b_sh_wr_iters; i++)
          B_ptr[i] += b_sh_stride - b_gl_rd_delta_o * k_tiles;
        if (slice_col == 0) {
          #pragma unroll
          for (int i = 0; i < b_sh_wr_iters; i++)
            B_ptr[i] -= b_gl_stride;
        }
        s3_gl_rd = s3_sh_stride * slice_col + threadIdx.x;
        s2_gl_rd = s2_sh_stride * slice_col + threadIdx.x;
        start_pipes();
      }
    }
  }
}




// 8 warps are a good choice since every SM has 4 schedulers and having more
// than 1 warp per schedule allows some more latency hiding. At the same time,
// we want relatively few warps to have many registers per warp and small tiles.
const int USER_THREADS = 256; // Note: This is only used with user-provided thread_k/n
const int STAGES = 4; // 4 pipeline stages fit into shared memory
// const int SHARED_MEM = 96 * 1024; // max shared memory on compute capability 8.6 (< 8.0)

static constexpr int min_thread_n = 64;
static constexpr int min_thread_k = 64;

static constexpr int tile_size = 16;
static constexpr int max_par = 16;

static constexpr int pack_factor_4bit =
    8;  // We have 8 4-bit vals inside a 32 bit

typedef struct {
  int thread_k;
  int thread_n;
  int num_threads;
} thread_config_t;

thread_config_t small_batch_thread_configs[] = {
    // Ordered by priority

    // thread_k, thread_n, num_threads
    {128, 128, 256},  // Default
    {128, 64, 128},   // Reduce N 2X, same K
    {64, 256, 256},   // Reduce K 2X, increase N 2X
    {64, 128, 128},   // Reduce K 2X, same N
};

thread_config_t large_batch_thread_configs[] = {
    // Ordered by priority

    // thread_k, thread_n, num_threads
    {64, 256, 256},   // Default
    {128, 128, 256},  // Reduce N 2X, increase K 2X
    {64, 128, 128},   // Reduce N 2X, same K
    {128, 64, 128},   // Reduce N 4X, increase K 2X
};

bool is_valid_config(thread_config_t const& th_config, int prob_m, int prob_n,
                     int prob_k) {
  // Sanity
  if (th_config.thread_k == -1 || th_config.thread_n == -1 ||
      th_config.num_threads == -1) {
    return false;
  }

  // Verify K/N are divisible by thread K/N
  if (prob_k % th_config.thread_k != 0 || prob_n % th_config.thread_n != 0) {
    return false;
  }

  // thread_k can be only 128 or 64 (because it must be less than groupsize
  // which is 128)
  if (th_config.thread_k != 128 && th_config.thread_k != 64) {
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

  return true;
}

thread_config_t determine_thread_config(int prob_m, int prob_n, int prob_k) {
  if (prob_m <= 16) {
    for (auto th_config : small_batch_thread_configs) {
      if (is_valid_config(th_config, prob_m, prob_n, prob_k)) {
        return th_config;
      }
    }

  } else {
    for (auto th_config : large_batch_thread_configs) {
      if (is_valid_config(th_config, prob_m, prob_n, prob_k)) {
        return th_config;
      }
    }
  }

  return thread_config_t{-1, -1, -1};
}

#define __CALL_IF(THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS,               \
                  GROUP_BLOCKS, NUM_THREADS)                                       \
  else if (thread_m_blocks == THREAD_M_BLOCKS &&                                   \
           thread_n_blocks == THREAD_N_BLOCKS &&                                   \
           thread_k_blocks == THREAD_K_BLOCKS &&                                   \
           group_blocks == GROUP_BLOCKS && num_threads == NUM_THREADS) {           \
    cudaFuncSetAttribute(cutlass_Marlin<NUM_THREADS, THREAD_M_BLOCKS, THREAD_N_BLOCKS,     \
                                THREAD_K_BLOCKS, STAGES, GROUP_BLOCKS>,            \
                         cudaFuncAttributeMaxDynamicSharedMemorySize,              \
                         max_shared_mem);                                          \
    cutlass_Marlin<NUM_THREADS, THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS,         \
           STAGES, GROUP_BLOCKS>                                                   \
        <<<blocks, NUM_THREADS, max_shared_mem, stream>>>(                         \
            A_ptr, B_ptr, C_ptr, D_ptr, s1_ptr, s2_ptr, s3_ptr,                    \
            prob_m, prob_n, prob_k, locks, bias_ptr, out_bf16);                    \
  }

#define CALL_IF(N_BLOCKS, K_BLOCKS, NUM_THREADS)    \
  __CALL_IF(1, N_BLOCKS, K_BLOCKS, -1, NUM_THREADS) \
  __CALL_IF(1, N_BLOCKS, K_BLOCKS, 8, NUM_THREADS)  \
  __CALL_IF(1, N_BLOCKS, K_BLOCKS, -1, NUM_THREADS) \
  __CALL_IF(1, N_BLOCKS, K_BLOCKS, 8, NUM_THREADS)  \
  __CALL_IF(2, N_BLOCKS, K_BLOCKS, -1, NUM_THREADS) \
  __CALL_IF(2, N_BLOCKS, K_BLOCKS, 8, NUM_THREADS)  \
  __CALL_IF(3, N_BLOCKS, K_BLOCKS, -1, NUM_THREADS) \
  __CALL_IF(3, N_BLOCKS, K_BLOCKS, 8, NUM_THREADS)  \
  __CALL_IF(4, N_BLOCKS, K_BLOCKS, -1, NUM_THREADS) \
  __CALL_IF(4, N_BLOCKS, K_BLOCKS, 8, NUM_THREADS)

const int ERR_PROB_SHAPE = 1;
const int ERR_KERN_SHAPE = 2;

int qqq_cuda(
  const void* A,
  const void* B,
        void* C, // int32 reduce buffer
        void* D, // 16-bit output
  const void* s1,
  const void* s2,
  const void* s3,
  const void* bias, // optional fp32 per-column bias, nullptr when absent
  bool out_bf16, // write bf16 output instead of fp16
  int prob_m,
  int prob_n,
  int prob_k,
  void* workspace,
  int groupsize = -1,
  int dev = 0,
  cudaStream_t stream = 0,
  int thread_k = -1,
  int thread_n = -1,
  int sms = -1,
  int max_par = 16
) {
  int tot_m = prob_m;
  int tot_m_blocks = ceildiv(tot_m, 16);
  int pad = 16 * tot_m_blocks - tot_m;

  if (sms == -1)
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  int max_shared_mem = 0;
  cudaDeviceGetAttribute(&max_shared_mem,
                         cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);

  // Set thread config
  thread_config_t th_config;
  if (thread_k != -1 && thread_n != -1) {
    // User-defined config
    th_config = thread_config_t{thread_k, thread_n, USER_THREADS};
  } else {
    // Auto config
    th_config = determine_thread_config(prob_m, prob_n, prob_k);
  }
  int group_blocks = (groupsize == -1) ? -1 : groupsize / 16;
  if (!is_valid_config(th_config, prob_m, prob_n, prob_k) || (group_blocks != -1 && prob_k % group_blocks != 0))
    return ERR_PROB_SHAPE;
  
  int num_threads = th_config.num_threads;
  thread_k = th_config.thread_k;
  thread_n = th_config.thread_n;
  int thread_k_blocks = thread_k / 16;
  int thread_n_blocks = thread_n / 16;
  int blocks = sms;

  if (groupsize == -1)
    assert(s3 == nullptr);
  if (prob_m == 0 || prob_n == 0 || prob_k == 0)
    return 0;
  
  const int4* A_ptr = (const int4*) A;
  const int4* B_ptr = (const int4*) B;
  int4* C_ptr = (int4*) C;
  int4* D_ptr = (int4*) D;
  const float* s1_ptr = (const float*) s1;
  const int4* s2_ptr = (const int4*) s2;
  const int4* s3_ptr = (const int4*) s3;
  const float* bias_ptr = (const float*) bias;

  int* locks = (int*) workspace;

  int ret = 0;
  for (int i = 0; i < tot_m_blocks; i += 4) {
    int thread_m_blocks = tot_m_blocks - i;
    prob_m = tot_m - 16 * i;
    int par = 1;
    if (thread_m_blocks > 4) {
      // Note that parallel > 1 currently only works for inputs without any padding
      par = (16 * thread_m_blocks - pad) / 64;
      if (par > max_par)
        par = max_par;
      prob_m = 64 * par;
      i += 4 * (par - 1);
      thread_m_blocks = 4;
    }
    
    // For compilation speed, we only define the kernel configurations that have seemed useful (in terms of performance)
    // in our testing, however many more are, in principle, possible.
    if (false) {}
    CALL_IF(8, 8, 256)
    CALL_IF(16, 4, 256)
    CALL_IF(8, 4, 128)
    CALL_IF(4, 8, 128)
    else
      ret = ERR_KERN_SHAPE;

    A_ptr += 16 * thread_m_blocks * (prob_k / 16) * par;
    D_ptr += 16 * thread_m_blocks * (prob_n / 8) * par;
    s1_ptr += 16 * thread_m_blocks * par;
  }

  return ret;
}

// Whether any launch of `qqq_cuda` reaches `global_reduce`, the only code
// that reads or writes the INT32 `C` buffer.  When every threadblock owns
// whole output-column slices (`iters % k_tiles == 0` for each batch chunk),
// `C` is never touched and one placeholder row keeps the pointer valid.
// Mirror `qqq_cuda`'s thread selection, batch chunking, group alignment and
// slice geometry so the Python allocator and this validator agree.
static bool qqq_gemm_uses_global_reduce(
  int prob_m,
  int prob_n,
  int prob_k,
  int groupsize,
  int thread_k,
  int thread_n,
  int sms,
  int max_par,
  int dev
) {
  if (prob_m <= 0 || prob_n <= 0 || prob_k <= 0)
    return false;
  if (sms == -1 &&
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
    return true;
  if (sms <= 0 || max_par <= 0)
    return true;

  thread_config_t th_config;
  if (thread_k != -1 && thread_n != -1) {
    th_config = thread_config_t{thread_k, thread_n, USER_THREADS};
  } else {
    th_config = determine_thread_config(prob_m, prob_n, prob_k);
  }
  int group_blocks = (groupsize == -1) ? -1 : groupsize / 16;
  if (!is_valid_config(th_config, prob_m, prob_n, prob_k) ||
      (group_blocks != -1 && prob_k % group_blocks != 0))
    return true;

  const int thread_k_blocks = th_config.thread_k / 16;
  const int thread_n_blocks = th_config.thread_n / 16;
  const int k_tiles = prob_k / 16 / thread_k_blocks;
  const int n_tiles = prob_n / 16 / thread_n_blocks;
  if (k_tiles <= 0 || n_tiles <= 0)
    return true;
  const int ratio = (group_blocks == -1) ? 1 : group_blocks / thread_k_blocks;
  if (ratio <= 0)
    return true;

  const int tot_m = prob_m;
  const int tot_m_blocks = ceildiv(tot_m, 16);
  const int pad = 16 * tot_m_blocks - tot_m;
  for (int i = 0; i < tot_m_blocks; i += 4) {
    int thread_m_blocks = tot_m_blocks - i;
    int launch_m = tot_m - 16 * i;
    if (thread_m_blocks > 4) {
      int par = (16 * thread_m_blocks - pad) / 64;
      if (par > max_par)
        par = max_par;
      launch_m = 64 * par;
      i += 4 * (par - 1);
      thread_m_blocks = 4;
    }
    int parallel = 1;
    if (launch_m > 16 * thread_m_blocks)
      parallel = launch_m / (16 * thread_m_blocks);
    int iters = ceildiv(k_tiles * n_tiles * parallel, sms);
    if (group_blocks != -1)
      iters = ratio * ceildiv(iters, ratio);
    if (iters % k_tiles != 0)
      return true;
  }
  return false;
}

void qqq_gemm(
  const torch::Tensor& A,
  const torch::Tensor& B,
        torch::Tensor& C,
        torch::Tensor& D,
  const torch::Tensor& s1,
  const torch::Tensor& s2,
  const torch::Tensor& s3,
        torch::Tensor& workspace,
  int thread_k = -1,
  int thread_n = -1,
  int sms = -1,
  int max_par = 8,
  const std::optional<torch::Tensor>& bias = std::nullopt
) {
  // ``qqq_cuda`` indexes A/B/C/D/scales through their data_ptr with no stride
  // argument, so every operand must be densely packed, live on the same CUDA
  // device, and match the problem geometry derived from A and B (#4740, #6824).
  if (A.dim() != 2)
    AT_ERROR("A must be 2-D, but got ", A.dim(), " dimensions.");
  if (A.scalar_type() != torch::kChar)
    AT_ERROR("A dtype must be int8, but got ", A.scalar_type(), ".");
  if (!A.is_contiguous())
    AT_ERROR("A must be contiguous; pack the quantized activation before the GEMM.");

  const auto device = A.device();
  const int prob_m = A.size(0);
  const int prob_k = A.size(1);

  if (B.dim() != 2)
    AT_ERROR("B must be 2-D, but got ", B.dim(), " dimensions.");
  if (B.scalar_type() != torch::kInt32)
    AT_ERROR("B dtype must be int32, but got ", B.scalar_type(), ".");
  if (!B.is_contiguous())
    AT_ERROR("B must be contiguous.");
  if (B.device() != device)
    AT_ERROR("B must be on the same device as A.");
  if (B.size(0) * 16 != prob_k)
    AT_ERROR("B has ", B.size(0), " packed k-blocks, incompatible with k=", prob_k, ".");
  if (B.size(1) % 2 != 0)
    AT_ERROR("B second dimension must be even (2 * n), but got ", B.size(1), ".");
  const int prob_n = B.size(1) / 2;

  if (max_par <= 0)
    AT_ERROR("max_par must be positive, but got ", max_par, ".");

  if (C.dim() != 2)
    AT_ERROR("C must be 2-D, but got ", C.dim(), " dimensions.");
  if (C.scalar_type() != torch::kInt32)
    AT_ERROR("C dtype must be int32, but got ", C.scalar_type(), ".");
  if (!C.is_contiguous())
    AT_ERROR("C must be contiguous.");
  if (C.device() != device)
    AT_ERROR("C must be on the same device as A.");
  // `global_reduce` predicates every C access with the live batch row, so a
  // batch up to 64 rows needs exactly its own rows (M=1 needs one row, not the
  // 16-row tile pitch).  A batch above 64 rows launches at most
  // min(max_par, m / 64) parallel 64-row problems and each problem owns 64
  // rows.  Allocating the full max_par * 64 rows for a small decode batch
  // would waste most of the per-call reduce buffer.
  // When the launch geometry never reaches `global_reduce`, one placeholder
  // row is enough; `qqq_cuda` still receives a valid, non-null pointer.
  const int64_t min_c_rows = prob_m <= 64
      ? static_cast<int64_t>(prob_m)
      : static_cast<int64_t>(std::min(max_par, prob_m / 64)) * 64;
  const int groupsize_hint = (s3.numel() != 0) ? 128 : -1;
  const bool needs_global_reduce =
      prob_m > 0 && prob_n > 0 && prob_k > 0 &&
      qqq_gemm_uses_global_reduce(
        prob_m, prob_n, prob_k, groupsize_hint, thread_k, thread_n,
        sms, max_par, A.get_device());
  const int64_t required_c_rows =
      (prob_m <= 0 || prob_n <= 0 || prob_k <= 0 || needs_global_reduce)
          ? min_c_rows
          : 1;
  if (C.size(0) < required_c_rows || C.size(1) != prob_n)
    AT_ERROR(
      "C must have shape (>= ", required_c_rows, ", ", prob_n, "), but got (",
      C.size(0), ", ", C.size(1), ")."
    );

  const auto d_dtype = D.scalar_type();
  if (d_dtype != torch::kFloat16 && d_dtype != torch::kBFloat16)
    AT_ERROR("D dtype must be float16 or bfloat16, but got ", d_dtype, ".");
  if (!D.is_contiguous())
    AT_ERROR("D must be contiguous.");
  if (D.dim() != 2)
    AT_ERROR("D must be 2-D, but got ", D.dim(), " dimensions.");
  if (D.device() != device)
    AT_ERROR("D must be on the same device as A.");
  if (D.size(0) != prob_m || D.size(1) != prob_n)
    AT_ERROR(
      "D must have shape (", prob_m, ", ", prob_n, "), but got (",
      D.size(0), ", ", D.size(1), ")."
    );

  if (s1.dtype() != torch::kFloat32)
    AT_ERROR("s1 dtype must be float32, but got ", s1.dtype(), ".");
  if (!s1.is_contiguous())
    AT_ERROR("s1 must be contiguous.");
  if (s1.device() != device)
    AT_ERROR("s1 must be on the same device as A.");
  if (s1.numel() != prob_m)
    AT_ERROR("s1 must have ", prob_m, " elements, but got ", s1.numel(), ".");

  if (s2.dtype() != torch::kFloat32)
    AT_ERROR("s2 dtype must be float32, but got ", s2.dtype(), ".");
  if (!s2.is_contiguous())
    AT_ERROR("s2 must be contiguous.");
  if (s2.device() != device)
    AT_ERROR("s2 must be on the same device as A.");
  if (s2.numel() != prob_n)
    AT_ERROR("s2 must have ", prob_n, " elements, but got ", s2.numel(), ".");

  if (s3.dtype() != torch::kFloat16)
    AT_ERROR("s3 dtype must be float16, but got ", s3.dtype(), ".");
  int groupsize = -1;
  const void* s3_ptr = nullptr;
  if (s3.numel() != 0) {
    if (s3.dim() != 2)
      AT_ERROR("s3 must be 2-D when non-empty, but got ", s3.dim(), " dimensions.");
    if (!s3.is_contiguous())
      AT_ERROR("s3 must be contiguous.");
    if (s3.device() != device)
      AT_ERROR("s3 must be on the same device as A.");
    if (s3.size(1) != prob_n)
      AT_ERROR("s3 second dimension must be ", prob_n, ", but got ", s3.size(1), ".");
    // The grouped kernel is instantiated only for eight 16-row blocks.
    constexpr int grouped_k = 128;
    if (prob_k % grouped_k != 0 || s3.size(0) != prob_k / grouped_k)
      AT_ERROR("s3 must have one scale row per 128 input features, but got ",
               s3.size(0), " rows for k=", prob_k, ".");
    groupsize = grouped_k;
    s3_ptr = s3.data_ptr();
  }

  // `workspace` is the zeroed `locks` array: one int32 per output tile of
  // `min_thread_n` (= 64) columns, for each of the `max_par` parallel problems
  // (see `locks[slice_col]` and the `locks += n_tiles` advance in `qqq_cuda`).
  // A 64-column problem selects the `thread_n = 64` config, so `n / 128` is
  // neither the minimum nor a safe bound.
  if (workspace.scalar_type() != torch::kInt32)
    AT_ERROR("workspace dtype must be int32, but got ", workspace.scalar_type(), ".");
  if (!workspace.is_contiguous())
    AT_ERROR("workspace must be contiguous.");
  if (workspace.device() != device)
    AT_ERROR("workspace must be on the same device as A.");
  const int64_t workspace_required =
    static_cast<int64_t>(ceildiv(prob_n, min_thread_n)) * static_cast<int64_t>(max_par);
  if (workspace.numel() < workspace_required)
    AT_ERROR("workspace must be of size at least ", workspace_required, ".");

  // The bias is added to the fp32 accumulator before the single output cast,
  // so it is staged in fp32 and in output-column order (#5725).
  const void* bias_ptr = nullptr;
  if (bias.has_value()) {
    const torch::Tensor& bias_tensor = bias.value();
    if (bias_tensor.scalar_type() != torch::kFloat32)
      AT_ERROR("bias dtype must be float32, but got ", bias_tensor.scalar_type(), ".");
    if (bias_tensor.numel() != prob_n)
      AT_ERROR("bias must have ", prob_n, " elements, but got ", bias_tensor.numel(), ".");
    if (!bias_tensor.is_contiguous())
      AT_ERROR("bias must be contiguous.");
    if (bias_tensor.device() != device)
      AT_ERROR("bias must be on the same device as A.");
    bias_ptr = bias_tensor.data_ptr();
  }
  int dev = A.get_device();
  int err = qqq_cuda(
    A.data_ptr(),
    B.data_ptr(),
    C.data_ptr(),
    D.data_ptr(),
    s1.data_ptr(),
    s2.data_ptr(),
    s3_ptr,
    bias_ptr,
    d_dtype == torch::kBFloat16,
    prob_m, prob_n, prob_k,
    workspace.data_ptr(),
    groupsize,
    dev,
    at::cuda::getCurrentCUDAStream(dev),
    thread_k,
    thread_n,
    sms,
    max_par
  );

  if (err == ERR_PROB_SHAPE) {
    AT_ERROR(
      "Problem (m=", prob_m, ", n=", prob_n, ", k=", prob_k, ")",
      " not compatible with thread_k=", thread_k, ", thread_n=", thread_n, "."
    );
  } else if (err == ERR_KERN_SHAPE) {
    AT_ERROR(
      "No kernel implementation for thread_k=", thread_k, ", thread_n=", thread_n, ", groupsize=", groupsize, "."
    );
  }
}
