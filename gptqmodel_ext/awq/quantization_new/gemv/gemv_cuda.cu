/*
 * Modified from NVIDIA [TRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/tree/d37b507f41a87457fe9f10f7459d08f5db235745/cpp/tensorrt_llm/kernels/weightOnlyBatchedGemv)
 * Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
@article{lin2023awq,
  title={AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration},
  author={Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and Dang, Xingyu and Han, Song},
  journal={arXiv},
  year={2023}
}
*/

#include <cuda_fp16.h>
#include <stdio.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <optional>
#include "gemv_cuda.h"
#include "../dequantize.cuh"
#define PACK_FACTOR 8
#define WARP_SIZE 32
#define MEM_ACCESS_SIZE 128


static inline __device__ float to_float(half src)
{
    return __half2float(src);
}

static inline __device__ float to_float(float src)
{
    return src;
}

// The kernels accumulate in FP32. A caller with a bias to add requests FP32
// output so the bias joins the complete reduction before the single rounding.
static inline __device__ void store_gemv_output(half* ptr, float value)
{
    *ptr = __float2half(value);
}

static inline __device__ void store_gemv_output(float* ptr, float value)
{
    *ptr = value;
}

// Optional bias fused into the FP32 accumulator before the single output
// rounding. A non-null pointer is either FP16 or FP32 as selected by
// bias_is_float.
// Contract: docs/awq-native-gemv-bias-epilogue.md
static inline __device__ float load_gemv_bias(
    const void* bias, int col, bool bias_is_float)
{
    if (bias == nullptr)
    {
        return 0.0f;
    }
    if (bias_is_float)
    {
        return reinterpret_cast<const float*>(bias)[col];
    }
    return __half2float(reinterpret_cast<const half*>(bias)[col]);
}

// Reduce sum within the warp using the tree reduction algorithm.
template <int Num, int WarpSize>
__device__ __forceinline__ static void warp_reduce(float* psum, float (*out_smem)[Num * 4])
{
  // kInterleave = 4
      float fpsum[Num];
      #pragma unroll
      for (int i = 0; i < Num; ++i)
      {
          fpsum[i] = to_float(psum[i]);
      }

      #pragma unroll
      for (int i = 0; i < Num; ++i)
      {
          // T0 + T1 + T8 + T9 + T16 + T17 + T24 + T25 (kInterleave = 4)
          fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 16);
          fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 8);
          fpsum[i] += __shfl_xor_sync(~0, fpsum[i], 1);
      }
      __syncthreads();
      int warp = threadIdx.x / WarpSize, lane = threadIdx.x % WarpSize;
      if (lane == 0 || lane == 2 || lane == 4 || lane == 6)
      {
          #pragma unroll
          for (int i = 0; i < Num; ++i)
          {
              out_smem[warp][i * 4 + lane / 2] = fpsum[i];
          }
      }
      __syncthreads();
};

__device__ __forceinline__ int make_divisible(int c, int divisor){
  return (c + divisor - 1) / divisor;
}

template <int NPerBlock, int Batch, int BlockSize, int GroupSize, typename output_t>
__global__ void cutlass_gemv_kernel(
  const half* inputs, const uint32_t* weight, const half* scales, const half* zeros, output_t* outputs,
  const void* __restrict__ bias, bool bias_is_float,
  const int IC, const int OC)
{
    const int kStride = 64;
    const int kElemsPerThread = MEM_ACCESS_SIZE / 4;
    const int kThreadsNumPerTile = kStride / kElemsPerThread;
    // assert(MEM_ACCESS_SIZE == 128);

    static constexpr int kShuffleSize = 32;
    static constexpr int kShuffleBasicTile = 2;
    static constexpr int kShuffleContinous = 4;
    static constexpr int kShuffleStrided = 4;

    constexpr int Num = NPerBlock * Batch;
    constexpr int kInterleave = 4;

    half local_inputs[kElemsPerThread];
    uint32_t local_qweights[MEM_ACCESS_SIZE / 32];
    half half_weight_buffer[kElemsPerThread]; 
    half dequantized_weight[kElemsPerThread * NPerBlock];
    half local_scale[NPerBlock];
    half local_scaled_zeros[NPerBlock];

    float psum[Num];
    for (int i = 0; i < Num; ++i)
        psum[i] = 0.f;
    
    extern __shared__ uint8_t shmem[];
    float(*out_smem)[Num * kInterleave] = reinterpret_cast<float(*)[Num * kInterleave]>(shmem);

    const int blk_row_offset = blockIdx.x * NPerBlock * kInterleave;
    const int thd_row_offset = (threadIdx.x / kThreadsNumPerTile) % kInterleave;
    const int act_k_offset = threadIdx.x / (kThreadsNumPerTile * kInterleave) * kStride
                               + (threadIdx.x % kThreadsNumPerTile) * kElemsPerThread;
    const int group_offset = act_k_offset / GroupSize;
    // TODO: use make_divisible
    const uint32_t* blk_weight_ptr = weight + blk_row_offset * IC / PACK_FACTOR;
    const half* scale_ptr = scales + blk_row_offset + thd_row_offset + group_offset * OC;
    const half* zeros_ptr = zeros + blk_row_offset + thd_row_offset + group_offset * OC;
    const half* inputs_ptr = inputs + act_k_offset;

    const int act_forward_step = BlockSize * kElemsPerThread / kInterleave;
    const int scale_forward_step = act_forward_step / GroupSize * OC;

    // Main loop iteration, each block completes the outputs for several OCs
    for (int kk = threadIdx.x * kElemsPerThread; kk < IC * kInterleave; kk += BlockSize * kElemsPerThread)
    {
        // Load qweight, scales and scaled_zeros
        #pragma unroll
        for (int idx = 0; idx < NPerBlock; ++idx)
        {
            // use float4 to load weights, each thread load 32 int4 numbers (1 x float4, 128 bit)
            *((float4*)(local_qweights)) = 
                *((float4*)(blk_weight_ptr + (idx * kInterleave * IC + kk)/ PACK_FACTOR));
            local_scale[idx] = *(scale_ptr + idx * kInterleave);
            local_scaled_zeros[idx] = *(zeros_ptr + idx * kInterleave);
            
            // Map int4 qweight to fp format 
            #pragma unroll
            for (int i = 0; i < MEM_ACCESS_SIZE / 32; ++i)
            {
                // Converts 32 bits (8 x int4) to 8 fp16
                dequantize_s4_to_fp16x2(*reinterpret_cast<half2 *>(local_qweights + i), reinterpret_cast<uint4 *>(half_weight_buffer + i * PACK_FACTOR));
            }

            // Dequantize (apply s/z) and shuffle elements to match the weight packing format
            #pragma unroll
            for (int i = 0; i < kShuffleContinous; ++i)
            {
                #pragma unroll
                for (int j = 0; j < kShuffleStrided; ++j)
                {
                    half2 w = 
                        *reinterpret_cast<half2*>(
                          half_weight_buffer + (i + j * kShuffleContinous)* kShuffleBasicTile
                        );
                    w = __hfma2(w, __half2half2(local_scale[idx]), __half2half2(local_scaled_zeros[idx]));
                    dequantized_weight[((i * kShuffleStrided + j) * kShuffleBasicTile + 0) 
                          * NPerBlock + idx]
                        = w.x;
                    dequantized_weight[((i * kShuffleStrided + j) * kShuffleBasicTile + 1)
                            * NPerBlock + idx]
                        = w.y;
                }
            }            
        }  
        #pragma unroll
        for (int batch_idx = 0; batch_idx < Batch; ++batch_idx)
        {
            const half* local_inputs_ptr = inputs_ptr + batch_idx * IC;
            #pragma unroll
            for (int idx = 0; idx < kElemsPerThread / 8; ++idx)
            {
                // load activation, 8 halves (128 bits) / step.
                *((float4*)(local_inputs + idx * 8)) = *((float4*)(local_inputs_ptr + idx * 8));
            }
            // Perform the MACs
            #pragma unroll
            for (int x = 0; x < NPerBlock / 2; ++x)
            {
                #pragma unroll
                for (int y = 0; y < kElemsPerThread; ++y)
                {
                    #pragma unroll
                    for (int lane = 0; lane < 2; ++lane) {
                        const int index = batch_idx * NPerBlock + x * 2 + lane;
                        psum[index] = fmaf(__half2float(dequantized_weight[y * NPerBlock + x * 2 + lane]),
                                           __half2float(local_inputs[y]), psum[index]);
                    }
                }
            }
        }
        inputs_ptr += act_forward_step;
        scale_ptr += scale_forward_step;
        zeros_ptr += scale_forward_step;
    }

    warp_reduce<Num, WARP_SIZE>(psum, out_smem);

    // Num * Interleave = batch * NPerBlock * Interleave -> 1 thread_block write back num
    for (int i = threadIdx.x; i < Num * kInterleave; i += BlockSize)
    {
        int batch_idx = i / (NPerBlock * kInterleave);
        int oc_idx = i % (NPerBlock * kInterleave);
        float acc = 0.f;
        for (int j = 0; j < BlockSize / WARP_SIZE; ++j)
        {
            acc += out_smem[j][i];
        }
        const int out_col = blk_row_offset + oc_idx;
        store_gemv_output(
            outputs + batch_idx * OC + out_col,
            acc + load_gemv_bias(bias, out_col, bias_is_float));
    }
}

/*
Computes GEMV (PyTorch interface).

Args:
  _in_feats: tensor of shape [B, IC];
  _kernel: int tensor of shape [OC, IC // 8];
  _zeros: int tensor of shape [OC, IC // G // 8];
  _scaling_factors: tensor of shape [OC, IC // G];
  blockDim_x: size of thread block, dimension x, where blockDim_x * workload_per_thread = IC;
  blockDim_y: size of thread block, dimension y, where blockDim_y * gridDim_y = OC;

Returns:
  out_feats: tensor of shape [B, OC];
*/
template <typename output_t>
static void launch_gemv_forward_decode(
    int m,
    int n,
    int k,
    dim3 num_blocks,
    dim3 num_threads,
    size_t smem_size,
    const half* in_feats,
    const uint32_t* kernel,
    const half* scaling_factors,
    const half* zeros,
    output_t* out_feats,
    const void* bias,
    bool bias_is_float)
{
    static constexpr int N_PER_BLOCK = 2;
    static constexpr int BLOCK_SIZE = 256;
    // Launch on PyTorch's current stream so decode is ordered with the input
    // producer and stays legal under CUDA graph capture.
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    switch (m)
    {
    case 1:
      cutlass_gemv_kernel<N_PER_BLOCK, 1, BLOCK_SIZE, 128, output_t><<<num_blocks, num_threads, smem_size, stream>>>(
        in_feats, kernel, scaling_factors, zeros, out_feats, bias, bias_is_float, k, n
      );
      break;
    case 2:
      cutlass_gemv_kernel<N_PER_BLOCK, 2, BLOCK_SIZE, 128, output_t><<<num_blocks, num_threads, smem_size, stream>>>(
        in_feats, kernel, scaling_factors, zeros, out_feats, bias, bias_is_float, k, n
      );
      break;
    case 3:
      cutlass_gemv_kernel<N_PER_BLOCK, 3, BLOCK_SIZE, 128, output_t><<<num_blocks, num_threads, smem_size, stream>>>(
        in_feats, kernel, scaling_factors, zeros, out_feats, bias, bias_is_float, k, n
      );
      break;
    case 4:
      cutlass_gemv_kernel<N_PER_BLOCK, 4, BLOCK_SIZE, 128, output_t><<<num_blocks, num_threads, smem_size, stream>>>(
        in_feats, kernel, scaling_factors, zeros, out_feats, bias, bias_is_float, k, n
      );
      break;
    case 5:
      cutlass_gemv_kernel<N_PER_BLOCK, 5, BLOCK_SIZE, 128, output_t><<<num_blocks, num_threads, smem_size, stream>>>(
        in_feats, kernel, scaling_factors, zeros, out_feats, bias, bias_is_float, k, n
      );
      break;
    case 6:
      cutlass_gemv_kernel<N_PER_BLOCK, 6, BLOCK_SIZE, 128, output_t><<<num_blocks, num_threads, smem_size, stream>>>(
        in_feats, kernel, scaling_factors, zeros, out_feats, bias, bias_is_float, k, n
      );
      break;
    case 7:
      cutlass_gemv_kernel<N_PER_BLOCK, 7, BLOCK_SIZE, 128, output_t><<<num_blocks, num_threads, smem_size, stream>>>(
        in_feats, kernel, scaling_factors, zeros, out_feats, bias, bias_is_float, k, n
      );
      break;
    default:
      throw std::runtime_error("Unsupported batch size for gemv kernel.\n");
    }
}

static void validate_gemv_fast_decode_args(
    const torch::Tensor& in_feats,
    const torch::Tensor& kernel,
    const torch::Tensor& scaling_factors,
    const torch::Tensor& zeros,
    int m,
    int n,
    int k,
    int group_size,
    const std::optional<torch::Tensor>& bias)
{
    TORCH_CHECK(in_feats.is_cuda(), "AWQ GEMV_FAST decode expects CUDA input activations.");
    TORCH_CHECK(kernel.is_cuda() && scaling_factors.is_cuda() && zeros.is_cuda(),
                "AWQ GEMV_FAST decode expects all tensors on CUDA.");
    TORCH_CHECK(in_feats.dim() >= 1,
                "AWQ GEMV_FAST decode expects input activations with at least one dimension.");
    TORCH_CHECK(kernel.dim() == 2 && scaling_factors.dim() == 2 && zeros.dim() == 2,
                "AWQ GEMV_FAST decode expects 2D packed weights, scales, and zero-points.");
    TORCH_CHECK(in_feats.is_contiguous() && kernel.is_contiguous() &&
                    scaling_factors.is_contiguous() && zeros.is_contiguous(),
                "AWQ GEMV_FAST decode expects contiguous input, weights, scales, and zero-points.");
    TORCH_CHECK(in_feats.scalar_type() == at::kHalf,
                "AWQ GEMV_FAST decode only supports float16 activations.");
    TORCH_CHECK(scaling_factors.scalar_type() == at::kHalf &&
                    zeros.scalar_type() == at::kHalf,
                "AWQ GEMV_FAST decode only supports float16 scales and zero-points.");
    TORCH_CHECK(kernel.scalar_type() == at::kShort,
                "AWQ GEMV_FAST decode packed weights must be int16.");
    TORCH_CHECK(in_feats.device() == kernel.device() &&
                    in_feats.device() == scaling_factors.device() &&
                    in_feats.device() == zeros.device(),
                "AWQ GEMV_FAST decode tensors must be on the same CUDA device.");
    TORCH_CHECK(group_size == 128,
                "AWQ GEMV_FAST decode supports group_size 128 only.");
    TORCH_CHECK(m >= 1 && m <= 7,
                "AWQ GEMV_FAST decode supports 1 <= m <= 7.");
    TORCH_CHECK(k > 0 && k % 64 == 0,
                "AWQ GEMV_FAST decode input channels must be a positive multiple of 64.");
    TORCH_CHECK(n > 0 && n % 8 == 0,
                "AWQ GEMV_FAST decode output channels must be a positive multiple of 8.");
    TORCH_CHECK(in_feats.size(-1) == k,
                "AWQ GEMV_FAST decode k does not match the input channels.");
    TORCH_CHECK(m == in_feats.numel() / in_feats.size(-1),
                "AWQ GEMV_FAST decode m must equal the number of input rows.");
    TORCH_CHECK(kernel.size(0) * 4 == n,
                "AWQ GEMV_FAST decode n does not match the packed weight rows.");
    TORCH_CHECK(kernel.size(1) == k,
                "AWQ GEMV_FAST decode packed weight shape does not match k.");
    const int64_t groups = (static_cast<int64_t>(k) + group_size - 1) / group_size;
    TORCH_CHECK(scaling_factors.size(0) >= groups && scaling_factors.size(1) == n,
                "AWQ GEMV_FAST decode scale shape does not match n and k / group_size.");
    TORCH_CHECK(zeros.size(0) >= groups && zeros.size(1) == n,
                "AWQ GEMV_FAST decode zero-point shape does not match n and k / group_size.");
    if (bias.has_value()) {
        const torch::Tensor& bias_tensor = *bias;
        TORCH_CHECK(bias_tensor.is_cuda() &&
                        bias_tensor.device() == in_feats.device(),
                    "AWQ GEMV_FAST decode bias must be on the same CUDA device.");
        TORCH_CHECK(bias_tensor.dim() == 1 && bias_tensor.size(0) == n,
                    "AWQ GEMV_FAST decode bias must be a 1D tensor of length n.");
        TORCH_CHECK(bias_tensor.is_contiguous(),
                    "AWQ GEMV_FAST decode bias must be contiguous.");
        TORCH_CHECK(bias_tensor.scalar_type() == at::kHalf ||
                        bias_tensor.scalar_type() == at::kFloat,
                    "AWQ GEMV_FAST decode bias must be float16 or float32.");
    }
}

torch::Tensor gemv_forward_cuda_decode(
    torch::Tensor _in_feats,
    torch::Tensor _kernel,
    torch::Tensor _scaling_factors,
    torch::Tensor _zeros,
    int m,
    int n,
    int k,
    int group_size,
    bool fp32_output,
    const std::optional<torch::Tensor>& _bias)
{
    validate_gemv_fast_decode_args(
        _in_feats, _kernel, _scaling_factors, _zeros, m, n, k, group_size, _bias);

    const at::cuda::OptionalCUDAGuard device_guard(device_of(_in_feats));

    std::vector<int64_t> output_shape = _in_feats.sizes().vec();
    output_shape.back() = n;

    auto in_feats = reinterpret_cast<half*>(_in_feats.data_ptr<at::Half>());
    auto kernel = reinterpret_cast<uint32_t*>(_kernel.data_ptr());
    auto zeros = reinterpret_cast<half*>(_zeros.data_ptr<at::Half>());
    auto scaling_factors = reinterpret_cast<half*>(_scaling_factors.data_ptr<at::Half>());
    const void* bias = nullptr;
    bool bias_is_float = false;
    if (_bias.has_value()) {
        bias_is_float = _bias->scalar_type() == at::kFloat;
        bias = bias_is_float
                   ? static_cast<const void*>(_bias->data_ptr<float>())
                   : static_cast<const void*>(_bias->data_ptr<at::Half>());
    }

    // A caller can request FP32 output, or pass a bias to fuse into the FP32
    // accumulator before the single rounding into the activation dtype.
    auto options = torch::TensorOptions()
        .dtype(fp32_output ? at::kFloat : _in_feats.scalar_type())
        .device(_in_feats.device());
    at::Tensor _out_feats = torch::empty(output_shape, options);

    static constexpr int N_PER_BLOCK = 2;
    static constexpr int K_INTERLEAVE = 4;
    static constexpr int BLOCK_SIZE = 256;
    static constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

    dim3 num_blocks(n / N_PER_BLOCK / K_INTERLEAVE);
    dim3 num_threads(BLOCK_SIZE);
    // warp_reduce() writes one float accumulator tile per warp into extern shared memory
    size_t smem_size = sizeof(float) * NUM_WARPS * N_PER_BLOCK * m * K_INTERLEAVE;

    if (fp32_output)
    {
      launch_gemv_forward_decode<float>(
        m, n, k, num_blocks, num_threads, smem_size,
        in_feats, kernel, scaling_factors, zeros, _out_feats.data_ptr<float>(),
        bias, bias_is_float
      );
    }
    else
    {
      launch_gemv_forward_decode<half>(
        m, n, k, num_blocks, num_threads, smem_size,
        in_feats, kernel, scaling_factors, zeros,
        reinterpret_cast<half*>(_out_feats.data_ptr<at::Half>()),
        bias, bias_is_float
      );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return _out_feats;
}
