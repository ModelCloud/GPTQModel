// Inspired by https://github.com/ankan-ban/llama_cu_awq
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
#define VECTORIZE_FACTOR 8
#define Q_VECTORIZE_FACTOR 8
#define PACK_FACTOR 8
#define WARP_SIZE 32


// Reduce sum within the warp using the tree reduction algorithm.
__device__ __forceinline__ float warp_reduce_sum(float sum) {
  #pragma unroll
  for(int i = 4; i >= 0; i--){
    sum += __shfl_down_sync(0xffffffff, sum, 1<<i);
  }
  /*
  // Equivalent to the following tree reduction implementation:
  sum += __shfl_down_sync(0xffffffff, sum, 16);
  sum += __shfl_down_sync(0xffffffff, sum, 8);
  sum += __shfl_down_sync(0xffffffff, sum, 4);
  sum += __shfl_down_sync(0xffffffff, sum, 2);
  sum += __shfl_down_sync(0xffffffff, sum, 1);
  */
  return sum;
}

__device__ __forceinline__ int make_divisible(int c, int divisor){
  return (c + divisor - 1) / divisor;
}

// The native GEMV kernels accumulate in FP32. Keep the store explicit so a
// caller that still has a bias to add can request FP32 output and pay a single
// rounding after the bias join.
__device__ __forceinline__ void store_gemv_output(half* ptr, float value) {
  *ptr = __float2half(value);
}

__device__ __forceinline__ void store_gemv_output(float* ptr, float value) {
  *ptr = value;
}

// Optional bias fused into the FP32 reduction before the single output
// rounding. A non-null pointer is either FP16 or FP32 as selected by
// bias_is_float.
// Contract: docs/awq-native-gemv-bias-epilogue.md
__device__ __forceinline__ float load_gemv_bias(
    const void* bias, int col, bool bias_is_float) {
  if (bias == nullptr) {
    return 0.0f;
  }
  if (bias_is_float) {
    return reinterpret_cast<const float*>(bias)[col];
  }
  return __half2float(reinterpret_cast<const half*>(bias)[col]);
}


/*
Computes GEMV (group_size = 64).

Args:
  inputs: vector of shape [batch_size, IC];
  weight: matrix of shape [OC, IC / 8];
  output: vector of shape [OC];
  zeros: matrix of shape [OC, IC / group_size / 8];
  scaling_factors: matrix of shape [OC, IC / group_size];

Notes:
  One cannot infer group_size from the shape of scaling factors.
  the second dimension is rounded up to a multiple of PACK_FACTOR.
*/
template <typename output_t>
__global__ void cutlass_gemv_kernel_g64(
  const float4* _inputs, const uint32_t* weight, const uint32_t* zeros, const half* scaling_factors, output_t* _outputs,
  const void* __restrict__ bias, bool bias_is_float,
  const int IC, const int OC){
    const int group_size = 64;
    float psum = 0;
    const int batch_idx = blockIdx.z;
    const int oc_idx = blockIdx.y * blockDim.y + threadIdx.y; 
    const float4* inputs = _inputs + batch_idx * IC / PACK_FACTOR;
    output_t* outputs = _outputs + batch_idx * OC;
    // This is essentially zeros_w.
    const int num_groups_packed = make_divisible(make_divisible(IC / group_size, PACK_FACTOR), 2) * 2;
    const int weight_w = IC / PACK_FACTOR;
    // TODO (Haotian): zeros_w is incorrect, after fixing we got misaligned address
    const int zeros_w = make_divisible(make_divisible(IC / group_size, PACK_FACTOR), 2) * 2;
    // consistent with input shape
    const int sf_w = make_divisible(make_divisible(IC / group_size, PACK_FACTOR), 2) * 2 * PACK_FACTOR;
    // if(blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) printf("%d %d %d %d %d\n", IC, group_size, PACK_FACTOR, zeros_w, sf_w);
    // tile size: 4 OC x 1024 IC per iter
    for(int packed_group_idx = 0; packed_group_idx < num_groups_packed / 2; packed_group_idx++){
      // 1024 numbers in one iteration across warp. Need 1024 / group_size zeros.
      uint64_t packed_zeros = *reinterpret_cast<const uint64_t*>(zeros + oc_idx * zeros_w + packed_group_idx * 2);
      uint32_t packed_weights[4];
      // use float4 to load weights, each thread load 32 int4 numbers (1 x float4)
      *((float4*)(packed_weights)) = *((float4*)(weight + oc_idx * weight_w + packed_group_idx * (WARP_SIZE * 4) + threadIdx.x * 4));
      // load scaling factors
      // g64: two threads -> 64 numbers -> 1 group; 1 warp = 16 groups.
      float scaling_factor = __half2float(scaling_factors[oc_idx * sf_w + packed_group_idx * 16 + (threadIdx.x / 2)]);
      float current_zeros = (float)((packed_zeros >> (threadIdx.x / 2 * 4)) & 0xF);
      int inputs_ptr_delta = packed_group_idx * WARP_SIZE * 4 + threadIdx.x * 4; 
      const float4* inputs_ptr = inputs + inputs_ptr_delta;
      // multiply 32 weights with 32 inputs
      #pragma unroll
      for (int ic_0 = 0; ic_0 < 4; ic_0++){
        // iterate over different uint32_t packed_weights in this loop
        uint32_t current_packed_weight = packed_weights[ic_0];
        half packed_inputs[PACK_FACTOR];
        // each thread load 8 inputs, starting index is packed_group_idx * 128 * 8 (because each iter loads 128*8)
        if (inputs_ptr_delta + ic_0 < IC / PACK_FACTOR) {
          *((float4*)packed_inputs) = *(inputs_ptr + ic_0);
          #pragma unroll
          for (int ic_1 = 0; ic_1 < PACK_FACTOR; ic_1++){
            // iterate over 8 numbers packed within each uint32_t number
            float current_single_weight_fp = (float)(current_packed_weight & 0xF);
            float dequantized_weight = scaling_factor * (current_single_weight_fp - current_zeros);
            //if(blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0 && ic_0 == 0 && ic_1 == 0 && packed_group_idx == 0) printf("%f %f %f %f %X %X\n", dequantized_weight, current_single_weight_fp, scaling_factor, current_zeros, current_packed_weight, packed_zeros);
            psum += dequantized_weight * __half2float(packed_inputs[ic_1]);
            current_packed_weight = current_packed_weight >> 4;
          }
        }
      }
    }
    psum = warp_reduce_sum(psum);
    if (threadIdx.x == 0) {
     store_gemv_output(outputs + oc_idx, psum + load_gemv_bias(bias, oc_idx, bias_is_float));
    }
}


/*
Computes GEMV (group_size = 128).

Args:
  inputs: vector of shape [batch_size, IC];
  weight: matrix of shape [OC, IC / 8];
  output: vector of shape [OC];
  zeros: matrix of shape [OC, IC / group_size / 8];
  scaling_factors: matrix of shape [OC, IC / group_size];

Notes:
  One cannot infer group_size from the shape of scaling factors.
  the second dimension is rounded up to a multiple of PACK_FACTOR.
*/
template <typename output_t>
__global__ void cutlass_gemv_kernel_g128(
  const float4* _inputs, const uint32_t* weight, const uint32_t* zeros, const half* scaling_factors, output_t* _outputs,
  const void* __restrict__ bias, bool bias_is_float,
  const int IC, const int OC){
    const int group_size = 128;
    float psum = 0;
    const int batch_idx = blockIdx.z;
    const int oc_idx = blockIdx.y * blockDim.y + threadIdx.y; 
    const float4* inputs = _inputs + batch_idx * IC / PACK_FACTOR;
    output_t* outputs = _outputs + batch_idx * OC;
    const int num_groups_packed = make_divisible(IC / group_size, PACK_FACTOR);
    const int weight_w = IC / PACK_FACTOR;
    // TODO (Haotian): zeros_w is incorrect, after fixing we got misaligned address
    const int zeros_w = make_divisible(IC / group_size, PACK_FACTOR);
    // consistent with input shape
    const int sf_w = make_divisible(IC / group_size, PACK_FACTOR) * PACK_FACTOR;
    //if(blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) printf("%d %d %d %d\n", IC, group_size, PACK_FACTOR, zeros_w);
    // tile size: 4 OC x 1024 IC per iter
    for(int packed_group_idx = 0; packed_group_idx < num_groups_packed; packed_group_idx++){
      // 1024 numbers in one iteration across warp. Need 1024 / group_size zeros.
      uint32_t packed_zeros = *(zeros + oc_idx * zeros_w + packed_group_idx);
      uint32_t packed_weights[4];
      // use float4 to load weights, each thread load 32 int4 numbers (1 x float4)
      *((float4*)(packed_weights)) = *((float4*)(weight + oc_idx * weight_w + packed_group_idx * (WARP_SIZE * 4) + threadIdx.x * 4));
      // load scaling factors
      // g128: four threads -> 128 numbers -> 1 group; 1 warp = 8 groups.
      float scaling_factor = __half2float(scaling_factors[oc_idx * sf_w + packed_group_idx * 8 + (threadIdx.x / 4)]);
      float current_zeros = (float)((packed_zeros >> (threadIdx.x / 4 * 4)) & 0xF);
      int inputs_ptr_delta = packed_group_idx * WARP_SIZE * 4 + threadIdx.x * 4; 
      const float4* inputs_ptr = inputs + inputs_ptr_delta;
      // multiply 32 weights with 32 inputs
      #pragma unroll
      for (int ic_0 = 0; ic_0 < 4; ic_0++){
        // iterate over different uint32_t packed_weights in this loop
        uint32_t current_packed_weight = packed_weights[ic_0];
        half packed_inputs[PACK_FACTOR];
        // each thread load 8 inputs, starting index is packed_group_idx * 128 * 8 (because each iter loads 128*8)
        if (inputs_ptr_delta + ic_0 < IC / PACK_FACTOR) {
          *((float4*)packed_inputs) = *(inputs_ptr + ic_0);
          #pragma unroll
          for (int ic_1 = 0; ic_1 < PACK_FACTOR; ic_1++){
            // iterate over 8 numbers packed within each uint32_t number
            float current_single_weight_fp = (float)(current_packed_weight & 0xF);
            float dequantized_weight = scaling_factor * (current_single_weight_fp - current_zeros);
            //if(blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0 && ic_0 == 0 && ic_1 == 0 && packed_group_idx == 0) printf("%f %f %f %f %X %X\n", dequantized_weight, current_single_weight_fp, scaling_factor, current_zeros, current_packed_weight, packed_zeros);
            psum += dequantized_weight * __half2float(packed_inputs[ic_1]);
            current_packed_weight = current_packed_weight >> 4;
          }
        }
      }
    }
    psum = warp_reduce_sum(psum);
    if (threadIdx.x == 0) {
     store_gemv_output(outputs + oc_idx, psum + load_gemv_bias(bias, oc_idx, bias_is_float));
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
static void launch_gemv_forward(
    int group_size,
    dim3 num_blocks,
    dim3 num_threads,
    cudaStream_t stream,
    const float4* in_feats,
    const uint32_t* kernel,
    const uint32_t* zeros,
    const half* scaling_factors,
    output_t* out_feats,
    int num_in_channels,
    int num_out_channels,
    const void* bias,
    bool bias_is_float)
{
    if (group_size == 64)
    {
      cutlass_gemv_kernel_g64<output_t><<<num_blocks, num_threads, 0, stream>>>(
        // pointers
        in_feats, kernel, zeros, scaling_factors, out_feats, bias, bias_is_float,
        // constants
        num_in_channels, num_out_channels
      );
    }
    else
    {
      cutlass_gemv_kernel_g128<output_t><<<num_blocks, num_threads, 0, stream>>>(
        // pointers
        in_feats, kernel, zeros, scaling_factors, out_feats, bias, bias_is_float,
        // constants
        num_in_channels, num_out_channels
      );
    }
}

torch::Tensor gemv_forward_cuda(
    torch::Tensor _in_feats,
    torch::Tensor _kernel,
    torch::Tensor _scaling_factors,
    torch::Tensor _zeros,
    int group_size,
    bool fp32_output,
    const std::optional<torch::Tensor>& _bias)
{
    // Validate the ABI before converting tensors to raw pointers. This turns
    // malformed layouts or cross-device buffers into actionable Python errors.
    TORCH_CHECK(_in_feats.is_cuda(), "AWQ GEMV expects CUDA input activations.");
    TORCH_CHECK(_kernel.is_cuda() && _scaling_factors.is_cuda() && _zeros.is_cuda(),
                "AWQ GEMV expects all tensors on CUDA.");
    TORCH_CHECK(_in_feats.dim() == 2, "AWQ GEMV expects 2D input activations.");
    TORCH_CHECK(_kernel.dim() == 2 && _scaling_factors.dim() == 2 && _zeros.dim() == 2,
                "AWQ GEMV expects 2D weights, scales, and zero-points.");
    TORCH_CHECK(_in_feats.is_contiguous() && _kernel.is_contiguous() &&
                    _scaling_factors.is_contiguous() && _zeros.is_contiguous(),
                "AWQ GEMV expects contiguous input, weights, scales, and zero-points.");
    TORCH_CHECK(_in_feats.scalar_type() == at::kHalf,
                "AWQ GEMV only supports float16 activations.");
    TORCH_CHECK(_scaling_factors.scalar_type() == at::kHalf,
                "AWQ GEMV only supports float16 scales.");
    TORCH_CHECK(_kernel.scalar_type() == at::kInt && _zeros.scalar_type() == at::kInt,
                "AWQ GEMV packed weights and zero-points must be int32.");
    TORCH_CHECK(_in_feats.device() == _kernel.device() &&
                    _in_feats.device() == _scaling_factors.device() &&
                    _in_feats.device() == _zeros.device(),
                "AWQ GEMV tensors must be on the same CUDA device.");
    TORCH_CHECK(group_size == 64 || group_size == 128,
                "AWQ GEMV supports group_size 64 or 128.");

    int num_in_feats = _in_feats.size(0);
    int num_in_channels = _in_feats.size(1);
    TORCH_CHECK(num_in_feats > 0, "AWQ GEMV does not support zero-row launches.");
    int num_out_channels = _kernel.size(0);
    TORCH_CHECK(num_in_channels > 0 && num_in_channels % 8 == 0,
                "AWQ GEMV input channels must be a positive multiple of 8.");
    TORCH_CHECK(num_in_channels % group_size == 0,
                "AWQ GEMV input channels must be divisible by group_size.");
    TORCH_CHECK(num_out_channels > 0 && num_out_channels % 4 == 0,
                "AWQ GEMV output channels must be a positive multiple of 4.");
    TORCH_CHECK(_kernel.size(1) == num_in_channels / 8,
                "AWQ GEMV packed weight shape does not match input channels.");
    const int num_groups = num_in_channels / group_size;
    const int group_alignment = group_size == 64 ? 2 : 1;
    const int packed_groups_unaligned = (num_groups + PACK_FACTOR - 1) / PACK_FACTOR;
    const int packed_groups = (packed_groups_unaligned + group_alignment - 1) /
                              group_alignment * group_alignment;
    TORCH_CHECK(_zeros.size(0) == num_out_channels &&
                    _zeros.size(1) == packed_groups,
                "AWQ GEMV packed zero-point shape does not match input channels.");
    TORCH_CHECK(_scaling_factors.size(0) == num_out_channels &&
                    _scaling_factors.size(1) == packed_groups * PACK_FACTOR,
                "AWQ GEMV scale shape does not match input channels.");
    const void* bias = nullptr;
    bool bias_is_float = false;
    if (_bias.has_value())
    {
        const torch::Tensor& bias_tensor = *_bias;
        TORCH_CHECK(bias_tensor.is_cuda() &&
                        bias_tensor.device() == _in_feats.device(),
                    "AWQ GEMV bias must be on the same CUDA device.");
        TORCH_CHECK(bias_tensor.dim() == 1 &&
                        bias_tensor.size(0) == num_out_channels,
                    "AWQ GEMV bias must be a 1D tensor of length n.");
        TORCH_CHECK(bias_tensor.is_contiguous(),
                    "AWQ GEMV bias must be contiguous.");
        TORCH_CHECK(bias_tensor.scalar_type() == at::kHalf ||
                        bias_tensor.scalar_type() == at::kFloat,
                    "AWQ GEMV bias must be float16 or float32.");
        bias_is_float = bias_tensor.scalar_type() == at::kFloat;
        bias = bias_is_float
                   ? static_cast<const void*>(bias_tensor.data_ptr<float>())
                   : static_cast<const void*>(bias_tensor.data_ptr<at::Half>());
    }

    // Kernels must follow the input tensor's device, not the caller's current
    // device (which may differ in multi-GPU inference).
    const at::cuda::OptionalCUDAGuard device_guard(device_of(_in_feats));
    // int kernel_volume = _out_in_map.size(1);
    auto in_feats = reinterpret_cast<float4*>(_in_feats.data_ptr<at::Half>());
    auto kernel = reinterpret_cast<uint32_t*>(_kernel.data_ptr<int>());
    auto zeros = reinterpret_cast<uint32_t*>(_zeros.data_ptr<int>());
    auto scaling_factors = reinterpret_cast<half*>(_scaling_factors.data_ptr<at::Half>());
    // auto out_in_map = _out_in_map.data_ptr<int>();
    // A caller with a bias to add asks for FP32 output so the bias joins the
    // complete FP32 reduction and the result is rounded exactly once.
    auto options = torch::TensorOptions()
        .dtype(fp32_output ? at::kFloat : _in_feats.scalar_type())
        .device(_in_feats.device());
    // kernel is [OC, IC]
    at::Tensor _out_feats = torch::empty({num_in_feats, _kernel.size(0)}, options);
    int num_out_feats = _out_feats.size(-2);
    num_out_channels = _out_feats.size(-1);
    int blockDim_z = num_out_feats;
    dim3 num_blocks(1, num_out_channels / 4, num_out_feats);
    dim3 num_threads(32, 4);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (fp32_output)
    {
      launch_gemv_forward<float>(
        group_size, num_blocks, num_threads, stream,
        in_feats, kernel, zeros, scaling_factors, _out_feats.data_ptr<float>(),
        num_in_channels, num_out_channels, bias, bias_is_float);
    }
    else
    {
      launch_gemv_forward<half>(
        group_size, num_blocks, num_threads, stream,
        in_feats, kernel, zeros, scaling_factors,
        reinterpret_cast<half*>(_out_feats.data_ptr<at::Half>()),
        num_in_channels, num_out_channels, bias, bias_is_float);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return _out_feats;
}
