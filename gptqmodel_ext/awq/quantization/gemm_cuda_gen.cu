/*

@article{lin2023awq,
  title={AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration},
  author={Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and Dang, Xingyu and Han, Song},
  journal={arXiv},
  year={2023}
}

 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "gemm_cuda.h"
#include "dequantize.cuh"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cstdlib>
#include <type_traits>
#include <optional>


// Pack two half values.
static inline __device__ __host__ unsigned
__pack_half2(const half x, const half y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

__device__ __forceinline__ int make_divisible(int c, int divisor){
  return (c + divisor - 1) / divisor;
}

// Each warp owns 8 consecutive rows of the 16-byte shared-memory staging
// tiles. A row with the 40-half stride starts 20 banks after the previous one,
// so consecutive rows overlap by four banks in a 128-bit store. Visiting the
// rows as 0,4,1,5,2,6,3,7 pairs rows whose bank ranges are disjoint, making
// both the stores and the existing ldmatrix reads bank-conflict free.
__device__ __forceinline__ int warp_row_permute(int row_in_warp) {
  return (row_in_warp >> 1) + ((row_in_warp & 1) << 2);
}

template <typename output_t>
__device__ __forceinline__ void store_accum_value(output_t* ptr, float value)
{
  *ptr = static_cast<output_t>(value);
}

template <>
__device__ __forceinline__ void store_accum_value<half>(half* ptr, float value)
{
  *ptr = __float2half(value);
}

template <>
__device__ __forceinline__ void store_accum_value<nv_bfloat16>(nv_bfloat16* ptr, float value)
{
  *ptr = __float2bfloat16(value);
}

// Optional bias fused into the FP32 split-K reduction before the single
// output rounding. A non-null pointer is either FP16 or FP32 as selected by
// bias_is_float.
// Contract: docs/awq-native-gemv-bias-epilogue.md
__device__ __forceinline__ float load_splitk_bias(
    const void* bias, int64_t col, bool bias_is_float)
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

template <typename scalar_t>
struct vec2_type;

template <>
struct vec2_type<half>
{
  using type = half2;
};

template <>
struct vec2_type<nv_bfloat16>
{
  using type = nv_bfloat162;
};

template <typename scalar_t>
using vec2_t = typename vec2_type<scalar_t>::type;

template <typename scalar_t>
__device__ __forceinline__ uint4 dequantize_s4_to_x2(uint32_t const& source);

template <>
__device__ __forceinline__ uint4 dequantize_s4_to_x2<half>(uint32_t const& source)
{
  return dequantize_s4_to_fp16x2(source);
}

template <>
__device__ __forceinline__ uint4 dequantize_s4_to_x2<nv_bfloat16>(uint32_t const& source)
{
  return dequantize_s4_to_bf16x2(source);
}

template <typename scalar_t>
__device__ __forceinline__ void apply_zero_and_scale(uint4& values_raw, const uint4& scales_raw, const uint4& zeros_raw);

template <>
__device__ __forceinline__ void apply_zero_and_scale<half>(uint4& values_raw, const uint4& scales_raw, const uint4& zeros_raw)
{
  static constexpr uint32_t ZERO = 0x0;
  asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(values_raw.x) : "r"(values_raw.x), "r"(zeros_raw.x));
  asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(values_raw.x) : "r"(values_raw.x), "r"(scales_raw.x), "r"(ZERO));
  asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(values_raw.y) : "r"(values_raw.y), "r"(zeros_raw.y));
  asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(values_raw.y) : "r"(values_raw.y), "r"(scales_raw.y), "r"(ZERO));
  asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(values_raw.z) : "r"(values_raw.z), "r"(zeros_raw.z));
  asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(values_raw.z) : "r"(values_raw.z), "r"(scales_raw.z), "r"(ZERO));
  asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(values_raw.w) : "r"(values_raw.w), "r"(zeros_raw.w));
  asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(values_raw.w) : "r"(values_raw.w), "r"(scales_raw.w), "r"(ZERO));
}

template <>
__device__ __forceinline__ void apply_zero_and_scale<nv_bfloat16>(uint4& values_raw, const uint4& scales_raw, const uint4& zeros_raw)
{
  auto* values = reinterpret_cast<nv_bfloat162*>(&values_raw);
  auto* scales = reinterpret_cast<const nv_bfloat162*>(&scales_raw);
  auto* zeros = reinterpret_cast<const nv_bfloat162*>(&zeros_raw);
#pragma unroll
  for (int i = 0; i < 4; ++i)
  {
    values[i] = __hmul2(__hsub2(values[i], zeros[i]), scales[i]);
  }
}

template <typename scalar_t>
__device__ __forceinline__ void mma_m16n8(float* C_warp, scalar_t* A_shared_warp, scalar_t* B_shared_warp)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  static_assert(std::is_same_v<scalar_t, half>, "BFloat16 AWQ GEMM requires CUDA_ARCH >= 800.");
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
    :  "=f"(((float *)(C_warp))[0]), "=f"(((float *)(C_warp))[1]), "=f"(((float *)(C_warp))[2]), "=f"(((float *)(C_warp))[3])
    : "r"(((unsigned *)(A_shared_warp + 0))[0]), "r"(((unsigned *)(A_shared_warp + 0))[1]), "r"(((unsigned *)(B_shared_warp + 0))[0]), "f"(((float *)(C_warp))[0]), "f"(((float *)(C_warp))[1]), "f"(((float *)(C_warp))[2]), "f"(((float *)(C_warp))[3]));
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
    :  "=f"(((float *)(C_warp))[0]), "=f"(((float *)(C_warp))[1]), "=f"(((float *)(C_warp))[2]), "=f"(((float *)(C_warp))[3])
    : "r"(((unsigned *)(A_shared_warp + 0))[2]), "r"(((unsigned *)(A_shared_warp + 0))[3]), "r"(((unsigned *)(B_shared_warp + 0))[1]), "f"(((float *)(C_warp))[0]), "f"(((float *)(C_warp))[1]), "f"(((float *)(C_warp))[2]), "f"(((float *)(C_warp))[3]));
#else
  if constexpr (std::is_same_v<scalar_t, half>)
  {
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      :  "=f"(((float *)(C_warp))[0]), "=f"(((float *)(C_warp))[1]), "=f"(((float *)(C_warp))[2]), "=f"(((float *)(C_warp))[3])
      : "r"(((unsigned *)(A_shared_warp + 0))[0]), "r"(((unsigned *)(A_shared_warp + 0))[1]), "r"(((unsigned *)(A_shared_warp + 0))[2]), "r"(((unsigned *)(A_shared_warp + 0))[3]), "r"(((unsigned *)(B_shared_warp + 0))[0]), "r"(((unsigned *)(B_shared_warp + 0))[1]), "f"(((float *)(C_warp))[0]), "f"(((float *)(C_warp))[1]), "f"(((float *)(C_warp))[2]), "f"(((float *)(C_warp))[3]));
  }
  else
  {
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      :  "=f"(((float *)(C_warp))[0]), "=f"(((float *)(C_warp))[1]), "=f"(((float *)(C_warp))[2]), "=f"(((float *)(C_warp))[3])
      : "r"(((unsigned *)(A_shared_warp + 0))[0]), "r"(((unsigned *)(A_shared_warp + 0))[1]), "r"(((unsigned *)(A_shared_warp + 0))[2]), "r"(((unsigned *)(A_shared_warp + 0))[3]), "r"(((unsigned *)(B_shared_warp + 0))[0]), "r"(((unsigned *)(B_shared_warp + 0))[1]), "f"(((float *)(C_warp))[0]), "f"(((float *)(C_warp))[1]), "f"(((float *)(C_warp))[2]), "f"(((float *)(C_warp))[3]));
  }
#endif
}

static void validate_bf16_device(torch::Device device);

namespace {

// Bound the transient split-K partial buffer. Rows are processed in whole
// CTA row tiles so the number of launched row tiles does not grow with
// chunking. See docs/awq-kernel-splitk.md ("Bounded split-K partial buffers").
constexpr int64_t kAwqSplitScratchBytes = 64LL * 1024 * 1024;
constexpr int kAwqGemmRowTile = 16;
constexpr int kAwqGemv2RowTile = 128;

int64_t awq_chunk_rows(
    int64_t rows,
    int64_t cols,
    int64_t splits,
    int64_t elem_bytes,
    int64_t row_tile)
{
  const int64_t row_bytes = cols * splits * elem_bytes;
  if (rows <= 0 || row_bytes <= 0)
  {
    return rows;
  }
  if (rows <= kAwqSplitScratchBytes / row_bytes)
  {
    return rows;
  }
  int64_t limit = std::max<int64_t>(1, kAwqSplitScratchBytes / row_bytes);
  if (row_tile > 1)
  {
    limit = (limit / row_tile) * row_tile;
    if (limit == 0)
    {
      limit = row_tile;
    }
  }
  return std::min(rows, limit);
}

template <typename output_t>
__global__ void cutlass_reduce_splitk_fp32_to_output_kernel(
    const float* __restrict__ partials,
    output_t* __restrict__ out,
    const void* __restrict__ bias,
    bool bias_is_float,
    int split_k_iters,
    int64_t total_elements,
    int64_t out_cols)
{
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

  for (; idx < total_elements; idx += stride)
  {
    float acc = 0.0f;
#pragma unroll 8
    for (int split_idx = 0; split_idx < split_k_iters; ++split_idx)
    {
      acc += partials[split_idx * total_elements + idx];
    }
    if (bias != nullptr)
    {
      acc += load_splitk_bias(bias, idx % out_cols, bias_is_float);
    }
    store_accum_value(out + idx, acc);
  }
}

template <typename output_t>
void launch_reduce_splitk_fp32_to_output(
    const float* partials,
    output_t* out,
    const void* bias,
    bool bias_is_float,
    int split_k_iters,
    int64_t total_elements,
    int64_t out_cols)
{
  const int threads = 256;
  const int64_t wanted_blocks = (total_elements + threads - 1) / threads;
  const int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(wanted_blocks, 4096)));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cutlass_reduce_splitk_fp32_to_output_kernel<output_t><<<blocks, threads, 0, stream>>>(
      partials, out, bias, bias_is_float, split_k_iters, total_elements, out_cols);
}

void reduce_splitk_fp32_into(
    const torch::Tensor& partials,
    torch::Tensor& out,
    int split_k_iters,
    const void* bias = nullptr,
    bool bias_is_float = false)
{
  TORCH_CHECK(out.is_contiguous(), "AWQ split-K reduction output must be contiguous");
  const int64_t total_elements = out.numel();
  const int64_t out_cols = out.size(-1);
  const float* partials_ptr = partials.data_ptr<float>();
  switch (out.scalar_type())
  {
  case at::kHalf:
    launch_reduce_splitk_fp32_to_output(
        partials_ptr, reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        bias, bias_is_float, split_k_iters, total_elements, out_cols);
    break;
  case at::kBFloat16:
    launch_reduce_splitk_fp32_to_output(
        partials_ptr, reinterpret_cast<nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        bias, bias_is_float, split_k_iters, total_elements, out_cols);
    break;
  case at::kFloat:
    launch_reduce_splitk_fp32_to_output(
        partials_ptr, reinterpret_cast<float*>(out.data_ptr<float>()),
        bias, bias_is_float, split_k_iters, total_elements, out_cols);
    break;
  default:
    TORCH_CHECK(false, "AWQ split-K reduction does not support output dtype ", out.scalar_type());
  }
}

void maybe_reduce_splitk_fp32_into(
    const torch::Tensor& partials,
    torch::Tensor& out,
    bool fused_splitk_reduce,
    const void* bias = nullptr,
    bool bias_is_float = false)
{
  // The fused reduce is a kernel choice, not an environment switch: the caller
  // passes it from KernelConfig so the same shape always takes the same path.
  if (!fused_splitk_reduce)
  {
    TORCH_CHECK(bias == nullptr,
                "AWQ fused bias requires the fused split-K reduction");
    auto reduced = partials.sum(0);
    out.copy_(reduced.scalar_type() == out.scalar_type() ? reduced : reduced.to(out.scalar_type()));
    return;
  }
  reduce_splitk_fp32_into(
      partials, out, static_cast<int>(partials.size(0)), bias, bias_is_float);
}

torch::Tensor maybe_reduce_splitk_fp32_to_output(
    torch::Tensor out_feats_tensor,
    at::ScalarType output_dtype,
    bool fused_splitk_reduce,
    const void* bias = nullptr,
    bool bias_is_float = false)
{
  if (!fused_splitk_reduce)
  {
    TORCH_CHECK(bias == nullptr,
                "AWQ fused bias requires the fused split-K reduction");
    return out_feats_tensor.sum(0).to(output_dtype);
  }
  auto options = torch::TensorOptions().dtype(output_dtype).device(out_feats_tensor.device());
  at::Tensor result = torch::empty({out_feats_tensor.size(1), out_feats_tensor.size(2)}, options);
  reduce_splitk_fp32_into(
      out_feats_tensor, result, static_cast<int>(out_feats_tensor.size(0)),
      bias, bias_is_float);
  return result;
}

} // namespace

template <typename scalar_t, typename output_t>
__global__ void __launch_bounds__(64) cutlass_gemm_forward_4bit_cuda_m16n128k32(int G, int split_k_iters, scalar_t* __restrict__ A, int* __restrict__ B, scalar_t* __restrict__ scaling_factors, int* __restrict__ zeros, int M, int IC, int OC, output_t* __restrict__ C)
{
  float C_warp[32];
  __shared__ scalar_t A_shared[16 * (32 + 8)];
  __shared__ scalar_t B_shared[32 * (128 + 8)];

  int j_factors1 = ((OC + 128 - 1) / 128);
  int blockIdx_x = 0;
  int blockIdx_y = blockIdx.x % ((M + 16 - 1) / 16 * j_factors1);
  int blockIdx_z = blockIdx.x / ((M + 16 - 1) / 16 * j_factors1);

  scalar_t A_shared_warp[8];
  scalar_t B_shared_warp[32];
  for (int j_0_4_init = 0; j_0_4_init < 4; ++j_0_4_init) {
    for (int i = 0; i < 8; ++i) {
      C_warp[(j_0_4_init * 8) + i] = 0.0;
    }
  }

  static constexpr int row_stride_warp = 32 * 8 / 32;
  static constexpr int row_stride = 2 * 32 * 8 / 128;
  bool ld_zero_flag = (threadIdx.y * 32 + threadIdx.x) * 8 < 128;
  // TODO: Haotian: blockIdx_y / j_factors1 in A loading to support bsz > 16
  bool ld_A_flag = (blockIdx_y / j_factors1 * 16 + threadIdx.y * row_stride_warp + threadIdx.x * 8 / 32) < M;     // threadIdx.y is warp_id
  // bool wb_C_flag = (threadIdx.x / 4) < M;

  scalar_t* A_ptr = A 
                + static_cast<int64_t>((((int)blockIdx_y) / j_factors1 * 16 + (((int)threadIdx.y) * row_stride_warp) + ((int)threadIdx.x) / (32 / 8))) * IC
                + (((int)threadIdx.x) % (32 / 8)) * 8;
  
  int* B_ptr = B
            + ((int)threadIdx.y) * (OC / 8) * 2
            + (((int)threadIdx.x) / (128 / 8)) * (OC / 8)
            + (((int)blockIdx_y) % j_factors1) * (128 / 8)
            + (((int)threadIdx.x) % (128 / 8)) * 1;
// Why * 1 in the above line?
                        
  scalar_t* A_shared_ptr = A_shared 
                    + ((int)threadIdx.y) * row_stride_warp * (32 + 8) 
                    + (((int)threadIdx.x) / (32 / 8)) * (32 + 8)
                    + (((int)threadIdx.x) % (32 / 8) ) * 8;

  scalar_t* B_shared_ptr = B_shared
                    + ((int)threadIdx.y) * (row_stride / 2) * (128 + 8)
                    + (((int)threadIdx.x) / (128 / 8)) * (128 + 8)
                    + (((int)threadIdx.x) % (128 / 8)) * 8;
  
  int* zeros_ptr = zeros
                + (((int)blockIdx_y) % j_factors1) * (128 / 8)
                + ((int)threadIdx.x) % (128 / 8);
  
  scalar_t* scaling_factors_ptr = scaling_factors
                            + (((int)blockIdx_y) % j_factors1) * (128) 
                            + (((int)threadIdx.x) % (128 / 8)) * 8;

  output_t* C_ptr = C 
              + static_cast<long long>(blockIdx_z) * M * OC        // blockIdz.x -> split_k dim
              + (((int)blockIdx_y) % j_factors1) * 128
              + ((int)threadIdx.y) * 64
              + (((int)threadIdx.x) % 4) * 2;

  // preload s.f. and zeros
  int k_bound = (IC / 32 + split_k_iters - 1) / split_k_iters;
  if ((k_bound - 1) * split_k_iters * 32 + blockIdx_z * 32 >= IC) k_bound -= 1;
  for (int _k_0_0 = 0; _k_0_0 < k_bound; ++_k_0_0) {
    int k_0_0 = _k_0_0 * split_k_iters + blockIdx_z;
    __syncthreads();
    // TODO: Haotian: blockIdx_y / j_factors1 in A loading to support bsz > 16
    if (ld_A_flag)
    {
      *(uint4*)(A_shared_ptr) = *(uint4*)(A_ptr + (k_0_0 * 32));
    }
    else
    {
      *(uint4*)(A_shared_ptr) = make_uint4(0, 0, 0, 0);
    }

    // for (int ax0_ax1_fused_0 = 0; ax0_ax1_fused_0 < 2; ++ax0_ax1_fused_0) {
    uint32_t zeros_loaded = *(uint32_t*)(zeros_ptr + k_0_0 * 32 / G * (OC / 8));
    uint4 B_loaded_zero = dequantize_s4_to_x2<scalar_t>(zeros_loaded);
    uint4 B_loaded_scale = *(uint4*)(scaling_factors_ptr + k_0_0 * 32 / G * (OC));
    /*
    if (blockIdx_z == 0 && blockIdx_y == 0 && k_0_0 == 0 && threadIdx.x == 0 && threadIdx.y == 0){
      printf("%x %x %x %x %x %x %x %x\n", B_loaded_scale.x, B_loaded_scale.y, B_loaded_scale.z, B_loaded_scale.w, B_loaded_zero.x, B_loaded_zero.y, B_loaded_zero.z, B_loaded_zero.w);
    }
    */
    // uint4 B_loaded_scale = make_uint4(0, 0, 0, 0);
    int* B_ptr_local = B_ptr + k_0_0 * 32 * (OC / 8);

    for (int ax0_ax1_fused_0 = 0; ax0_ax1_fused_0 < 8; ++ax0_ax1_fused_0) {

      // B: 32 x 136 (128+8) float16
      // each warp: 32 x 4
      // each thr: read 32 bit -> convert to 8xFP16 (a UINT4) -> scale and minus zero -> WB UINT4
      // *(uint4*)(B_shared + ((((ax0_ax1_fused_0 * 544) + (((int)threadIdx.y) * 272)) + ((((int)threadIdx.x) >> 4) * 136)) + ((((int)threadIdx.x) & 15) * 8))) = *(uint4*)(B + ((((((k_0_0 * 163840) + (ax0_ax1_fused_0 * 20480)) + (((int)threadIdx.y) * 10240)) + ((((int)threadIdx.x) >> 4) * 5120)) + (((int)blockIdx_y) * 128)) + ((((int)threadIdx.x) & 15) * 8)));
      // row stride in shared memory: (NWARPS * 32 * 8 / cta_N) 
      uint32_t B_loaded = *(uint32_t*)(B_ptr_local + ax0_ax1_fused_0 * row_stride * (OC / 8));
      uint4 B_loaded_values = dequantize_s4_to_x2<scalar_t>(B_loaded);
      apply_zero_and_scale<scalar_t>(B_loaded_values, B_loaded_scale, B_loaded_zero);
      /*
      if (ax0_ax1_fused_0 == 0 && blockIdx_z == 0 && blockIdx_y == 0 && k_0_0 == 0 && threadIdx.x == 17 && threadIdx.y == 0){
        printf("[x] %X %X %X %X\n", B_loaded_fp16.x, B_loaded_fp16.y, B_loaded_fp16.z, B_loaded_fp16.w);
      }
      */

      // write back
      *(uint4*)(B_shared_ptr + ax0_ax1_fused_0 * row_stride * (128 + 8)) = B_loaded_values;
    }
    __syncthreads();

    for (int k_0_1 = 0; k_0_1 < 2; ++k_0_1) {
      {
        unsigned int addr;
        asm volatile(
          "{ .reg .u64 addr; cvta.to.shared.u64 addr, %1; cvt.u32.u64 %0, addr; }\n"
          : "=r"(addr)
          : "l"((void *)((&(A_shared[(k_0_1 * 16)])) + (((((int)threadIdx.x) & 15) * 40) + ((((int)threadIdx.x) >> 4) * 8))))
        );


        asm volatile(
          "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
          "{%0, %1, %2, %3}, [%4];\n"
          : "=r"(((unsigned *)(A_shared_warp + 0))[0]), "=r"(((unsigned *)(A_shared_warp + 0))[1]), "=r"(((unsigned *)(A_shared_warp + 0))[2]), "=r"(((unsigned *)(A_shared_warp + 0))[3])
          : "r"(addr)
        );
      }

      for (int ax1_0 = 0; ax1_0 < 4; ++ax1_0) {
        {
          unsigned int addr;
          asm volatile(
            "{ .reg .u64 addr; cvta.to.shared.u64 addr, %1; cvt.u32.u64 %0, addr; }\n"
            : "=r"(addr)
            : "l"((void *)((&(B_shared[(((k_0_1 * 2176) + (((int)threadIdx.y) * 64)) + (ax1_0 * 16))])) + (((((int)threadIdx.x) & 15) * 136) + ((((int)threadIdx.x) >> 4) * 8))))
          );
          asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
            "{%0, %1, %2, %3}, [%4];\n"
            : "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[0]), "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[1]), "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[2]), "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[3])
            : "r"(addr)
          );
        }
      }
      for (int j_0_4 = 0; j_0_4 < 4; ++j_0_4) {
        mma_m16n8<scalar_t>(C_warp + (j_0_4 * 8), A_shared_warp, B_shared_warp + (j_0_4 * 8));
        mma_m16n8<scalar_t>(C_warp + ((j_0_4 * 8) + 4), A_shared_warp, B_shared_warp + ((j_0_4 * 8) + 4));
      }
    }
  }

// TODO: Shang: Hoist loop invariance.
  for (int ax1_0_1 = 0; ax1_0_1 < 4; ++ax1_0_1) {
    for (int local_id = 0; local_id < 8; ++local_id) {
      int row_offset = (((int)blockIdx_y) / j_factors1) * 16 + ((int)threadIdx.x) / 4 + (local_id % 4) / 2 * 8;
      if (row_offset < M)
      {
        store_accum_value(C_ptr + ax1_0_1 * 16 + static_cast<int64_t>(row_offset) * OC + (local_id / 4) * 8 + local_id % 2, C_warp[(ax1_0_1 * 8) + local_id]);
      }
    }
  }
}


template <typename scalar_t, typename output_t>
__global__ void __launch_bounds__(64) cutlass_gemm_forward_4bit_cuda_m16n64k32(int G, int split_k_iters, scalar_t* __restrict__ A, int* __restrict__ B, scalar_t* __restrict__ scaling_factors, int* __restrict__ zeros, int M, int IC, int OC, output_t* __restrict__ C)
{
  float C_warp[32];
  __shared__ scalar_t A_shared[16 * (32 + 8)];
  __shared__ scalar_t B_shared[32 * (64 + 8)];

  int j_factors1 = ((OC + 64 - 1) / 64);

  int blockIdx_x = 0;
  int blockIdx_y = blockIdx.x % ((M + 16 - 1) / 16 * j_factors1);
  int blockIdx_z = blockIdx.x / ((M + 16 - 1) / 16 * j_factors1);

  scalar_t A_shared_warp[8];
  scalar_t B_shared_warp[16];
  for (int j_0_4_init = 0; j_0_4_init < 2; ++j_0_4_init) {
    for (int i = 0; i < 8; ++i) {
      C_warp[(j_0_4_init * 8) + i] = 0.0;
    }
  }

  static constexpr int row_stride_warp = 32 * 8 / 32;
  static constexpr int row_stride = 2 * 32 * 8 / 64;
  bool ld_zero_flag = (threadIdx.y * 32 + threadIdx.x) * 8 < 64;
  bool ld_A_flag = (blockIdx_y / j_factors1 * 16 + threadIdx.y * row_stride_warp + threadIdx.x * 8 / 32) < M;

  scalar_t* A_ptr = A
                + static_cast<int64_t>((((int)blockIdx_y) / j_factors1 * 16 + (((int)threadIdx.y) * row_stride_warp) + ((int)threadIdx.x) / (32 / 8))) * IC
                + (((int)threadIdx.x) % (32 / 8)) * 8;

  int* B_ptr = B
            + ((int)threadIdx.y) * (OC / 8) * 4
            + (((int)threadIdx.x) / (64 / 8)) * (OC / 8)
            + (((int)blockIdx_y) % j_factors1) * (64 / 8)
            + (((int)threadIdx.x) % (64 / 8)) * 1;

  scalar_t* A_shared_ptr = A_shared
                    + ((int)threadIdx.y) * row_stride_warp * (32 + 8)
                    + (((int)threadIdx.x) / (32 / 8)) * (32 + 8)
                    + (((int)threadIdx.x) % (32 / 8) ) * 8;

  scalar_t* B_shared_ptr = B_shared
                    + ((int)threadIdx.y) * (row_stride / 2) * (64 + 8)
                    + (((int)threadIdx.x) / (64 / 8)) * (64 + 8)
                    + (((int)threadIdx.x) % (64 / 8)) * 8;

  int* zeros_ptr = zeros
                + (((int)blockIdx_y) % j_factors1) * (64 / 8)
                + ((int)threadIdx.x) % (64 / 8);

  scalar_t* scaling_factors_ptr = scaling_factors
                            + (((int)blockIdx_y) % j_factors1) * (64)
                            + (((int)threadIdx.x) % (64 / 8)) * 8;

  output_t* C_ptr = C
              + static_cast<long long>(blockIdx_z) * M * OC
              + (((int)blockIdx_y) % j_factors1) * 64
              + ((int)threadIdx.y) * 32
              + (((int)threadIdx.x) % 4) * 2;

  int k_bound = (IC / 32 + split_k_iters - 1) / split_k_iters;
  if ((k_bound - 1) * split_k_iters * 32 + blockIdx_z * 32 >= IC) k_bound -= 1;
  for (int _k_0_0 = 0; _k_0_0 < k_bound; ++_k_0_0) {
    int k_0_0 = _k_0_0 * split_k_iters + blockIdx_z;
    __syncthreads();
    if (ld_A_flag)
    {
      *(uint4*)(A_shared_ptr) = *(uint4*)(A_ptr + (k_0_0 * 32));
    }
    else
    {
      *(uint4*)(A_shared_ptr) = make_uint4(0, 0, 0, 0);
    }

    uint32_t zeros_loaded = *(uint32_t*)(zeros_ptr + k_0_0 * 32 / G * (OC / 8));
    uint4 B_loaded_zero = dequantize_s4_to_x2<scalar_t>(zeros_loaded);
    uint4 B_loaded_scale = *(uint4*)(scaling_factors_ptr + k_0_0 * 32 / G * (OC));
    int* B_ptr_local = B_ptr + k_0_0 * 32 * (OC / 8);

    for (int ax0_ax1_fused_0 = 0; ax0_ax1_fused_0 < 4; ++ax0_ax1_fused_0) {
      uint32_t B_loaded = *(uint32_t*)(B_ptr_local + ax0_ax1_fused_0 * row_stride * (OC / 8));
      uint4 B_loaded_values = dequantize_s4_to_x2<scalar_t>(B_loaded);
      apply_zero_and_scale<scalar_t>(B_loaded_values, B_loaded_scale, B_loaded_zero);
      *(uint4*)(B_shared_ptr + ax0_ax1_fused_0 * row_stride * (64 + 8)) = B_loaded_values;
    }
    __syncthreads();

    for (int k_0_1 = 0; k_0_1 < 2; ++k_0_1)
    {
      {
        unsigned int addr;
        asm volatile(
          "{ .reg .u64 addr; cvta.to.shared.u64 addr, %1; cvt.u32.u64 %0, addr; }\n"
          : "=r"(addr)
          : "l"((void *)((&(A_shared[(k_0_1 * 16)])) + (((((int)threadIdx.x) & 15) * 40) + ((((int)threadIdx.x) >> 4) * 8))))
        );
        asm volatile(
          "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
          "{%0, %1, %2, %3}, [%4];\n"
          : "=r"(((unsigned *)(A_shared_warp + 0))[0]), "=r"(((unsigned *)(A_shared_warp + 0))[1]), "=r"(((unsigned *)(A_shared_warp + 0))[2]), "=r"(((unsigned *)(A_shared_warp + 0))[3])
          : "r"(addr)
        );
      }

      for (int ax1_0 = 0; ax1_0 < 2; ++ax1_0)
      {
        unsigned int addr;
        asm volatile(
          "{ .reg .u64 addr; cvta.to.shared.u64 addr, %1; cvt.u32.u64 %0, addr; }\n"
          : "=r"(addr)
          : "l"((void *)((&(B_shared[(((k_0_1 * 1152) + (((int)threadIdx.y) * 32)) + (ax1_0 * 16))])) + (((((int)threadIdx.x) & 15) * 72) + ((((int)threadIdx.x) >> 4) * 8))))
        );
        asm volatile(
          "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
          "{%0, %1, %2, %3}, [%4];\n"
          : "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[0]), "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[1]), "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[2]), "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[3])
          : "r"(addr)
        );
      }

      for (int j_0_4 = 0; j_0_4 < 2; ++j_0_4)
      {
        mma_m16n8<scalar_t>(C_warp + (j_0_4 * 8), A_shared_warp, B_shared_warp + (j_0_4 * 8));
        mma_m16n8<scalar_t>(C_warp + ((j_0_4 * 8) + 4), A_shared_warp, B_shared_warp + ((j_0_4 * 8) + 4));
      }
    }
  }

  for (int ax1_0_1 = 0; ax1_0_1 < 2; ++ax1_0_1) {
    for (int local_id = 0; local_id < 8; ++local_id) {
      int row_offset = (((int)blockIdx_y) / j_factors1) * 16 + ((int)threadIdx.x) / 4 + (local_id % 4) / 2 * 8;
      if (row_offset < M)
      {
        store_accum_value(C_ptr + ax1_0_1 * 16 + static_cast<int64_t>(row_offset) * OC + (local_id / 4) * 8 + local_id % 2, C_warp[(ax1_0_1 * 8) + local_id]);
      }
    }
  }
}

template <int G, typename output_t>
__global__ void __launch_bounds__(128) cutlass_gemmv2_forward_4bit_cuda_m128n64k32(int split_k_iters, half* __restrict__ A, int* __restrict__ B, half* __restrict__ scaling_factors, int* zeros, int M, int IC, int OC, output_t* __restrict__ C)
{
  static constexpr uint32_t ZERO = 0x0;
  float C_warp[64];
  __shared__ half A_shared[128 * (32 + 8)];
  __shared__ half B_shared[64 * (32 + 8)];
  
  // __shared__ half scaling_factors_shared[64];
  // __shared__ half zeros_shared[64];

  int j_factors1 = ((OC + 64 - 1) / 64);

  int blockIdx_x = 0;
  int blockIdx_y = blockIdx.x % ((M + 128 - 1) / 128 * j_factors1);
  int blockIdx_z = blockIdx.x / ((M + 128 - 1) / 128 * j_factors1);
  
  half A_shared_warp[32];
  half B_shared_warp[16];
  for (int i_0_3_init = 0; i_0_3_init < 4; ++i_0_3_init) {
    for (int j_0_4_init = 0; j_0_4_init < 2; ++j_0_4_init) {
      for (int i = 0; i < 8; ++i) {
        C_warp[((i_0_3_init * 16) + (j_0_4_init * 8)) + i] = 0.0;
      }
    }
  }

  static constexpr int row_stride_warp = 32 * 8 / 32;
  static constexpr int row_stride_A = 4 * 32 * 8 / 32;
  static constexpr int row_stride = 4 * 32 * 8 / 32;
  const int make_divisible_multipler = 128 / G;
  const int zeros_w = make_divisible(make_divisible(IC / G, 8), make_divisible_multipler) * make_divisible_multipler;
  const int sf_w = zeros_w * 8;

  bool ld_zero_flag = (threadIdx.y * 32 + threadIdx.x) * 8 < 64;
  int row_in_warp = warp_row_permute(((int)threadIdx.x) / (32 / 8));
  int ld_A_row = (blockIdx_y / j_factors1 * 128 + threadIdx.y * row_stride_warp + row_in_warp);     // threadIdx.y is warp_id
  // bool wb_C_flag = (threadIdx.x / 4) < M;

  half* A_ptr = A 
                + static_cast<int64_t>((((int)blockIdx_y) / j_factors1 * 128 + (((int)threadIdx.y) * row_stride_warp) + row_in_warp)) * IC
                + (((int)threadIdx.x) % (32 / 8)) * 8;
  
  int* B_ptr = B
            + ((int)threadIdx.y) * (IC / 8) * 8
            + row_in_warp * (IC / 8)
            + (((int)blockIdx_y) % j_factors1) * 64 * (IC / 8)
            + (((int)threadIdx.x) % (32 / 8)) * 1;
  
// Why * 1 in the above line?
                        
  half* A_shared_ptr = A_shared 
                    + ((int)threadIdx.y) * row_stride_warp * (32 + 8) 
                    + row_in_warp * (32 + 8)
                    + (((int)threadIdx.x) % (32 / 8) ) * 8;

  half* B_shared_ptr = B_shared
                    + ((int)threadIdx.y) * (row_stride / 4) * (32 + 8)
                    + row_in_warp * (32 + 8)
                    + (((int)threadIdx.x) % (32 / 8)) * 8;
  

  int* zeros_ptr = zeros
                + ((int)threadIdx.y) * zeros_w * 8
                + row_in_warp * zeros_w
                + (((int)blockIdx_y) % j_factors1) * 64 * zeros_w
                // this term is zero
                + (((int)threadIdx.x) % (32 / 8)) / G ;
  
  half* scaling_factors_ptr = scaling_factors
                            + ((int)threadIdx.y) * sf_w * 8
                            + row_in_warp * sf_w
                            + (((int)blockIdx_y) % j_factors1) * (64) * sf_w
                            // this term is zero
                            + (((int)threadIdx.x) % (32 / 8)) * 8 / G;


  // Haotian: TBD, check, May 29 11:46 AM PST
  output_t* C_ptr = C 
              + static_cast<long long>(blockIdx_z) * M * OC        // blockIdx_z -> split_k dim
              + (((int)blockIdx_y) % j_factors1) * 64
              + (((int)threadIdx.y) / 2) * 32
              + (((int)threadIdx.x) % 4) * 2;

  // preload s.f. and zeros
  int k_bound = make_divisible(IC / 32, split_k_iters); // (IC / 32 + split_k_iters - 1) / split_k_iters;
  // k_bound counts 32-wide k-tiles owned by this split; k_0_0 below is a tile
  // index, so the bound must be compared against the tile count IC / 32 (not
  // the column count IC). The old comparison never fired for IC = 896 and
  // split_k_iters = 8, so splits 4..7 read tiles 28..31 past the row end.
  if ((k_bound - 1) * split_k_iters + blockIdx_z >= IC / 32) k_bound -= 1;
  
  // TODO (Haotian): load scales and zero points to smem

  for (int _k_0_0 = 0; _k_0_0 < k_bound; ++_k_0_0) {
    int k_0_0 = _k_0_0 * split_k_iters + blockIdx_z;
    __syncthreads();
    // TODO: Haotian: Here we assume M % cta_M = 0.
    for (int ax0_ax1_fused_0 = 0; ax0_ax1_fused_0 < 4; ++ax0_ax1_fused_0) 
    {
      if (ld_A_row + ax0_ax1_fused_0 * row_stride_A < M)
      {
        *(uint4*)(A_shared_ptr + ax0_ax1_fused_0 * row_stride_A * 40) = *(uint4*)(A_ptr + (ax0_ax1_fused_0 * row_stride_A * IC) + (k_0_0 * 32));
      }
      else
      {
        *(uint4*)(A_shared_ptr + ax0_ax1_fused_0 * row_stride_A * 40) = make_uint4(0, 0, 0, 0);
      }
    }


    int* zeros_ptr_local = zeros_ptr + k_0_0 * 32 / G / 8;
    half* scaling_factors_ptr_local = scaling_factors_ptr + k_0_0 * 32 / G;

    // uint4 B_loaded_scale = make_uint4(0, 0, 0, 0);
    int* B_ptr_local = B_ptr + k_0_0 * (32 / 8);

    for (int ax0_ax1_fused_0 = 0; ax0_ax1_fused_0 < 2; ++ax0_ax1_fused_0) {

      // B: 32 x 136 (128+8) float16
      // each warp: 32 x 4
      // each thr: read 32 bit -> convert to 8xFP16 (a UINT4) -> scale and minus zero -> WB UINT4
      // row stride in shared memory: (NWARPS * 32 * 8 / cta_N) 
      int B_loaded_current = *(B_ptr_local + ax0_ax1_fused_0 * row_stride * (IC / 8));
      int zeros_loaded = *(zeros_ptr_local + ax0_ax1_fused_0 * row_stride * zeros_w);
      zeros_loaded >>= ((k_0_0 * 32 / G) % 8) * 4;
      float current_zeros = (float)(zeros_loaded & 0xF);
      half scaling_factors_loaded = *(scaling_factors_ptr_local + ax0_ax1_fused_0 * row_stride * sf_w);
      half B_loaded_fp16[8];
      #pragma unroll
      for (int ic_1 = 0; ic_1 < 8; ic_1++){
        float current_single_weight_fp = (float)(B_loaded_current & 0xF);
        half dequantized_weight = __float2half(__half2float(scaling_factors_loaded) * (current_single_weight_fp - current_zeros));
        B_loaded_current = B_loaded_current >> 4;
        B_loaded_fp16[ic_1] = dequantized_weight;  
      }
      // write back
      *(uint4*)(B_shared_ptr + ax0_ax1_fused_0 * row_stride * (32 + 8)) = *reinterpret_cast<uint4*>(B_loaded_fp16);
    }
    __syncthreads();
    for (int k_0_1 = 0; k_0_1 < 2; ++k_0_1) {
      for (int ax0_0 = 0; ax0_0 < 4; ++ax0_0) {
        {
          unsigned int addr;
          asm volatile(
            "{ .reg .u64 addr; cvta.to.shared.u64 addr, %1; cvt.u32.u64 %0, addr; }\n"
            : "=r"(addr)
            : "l"((void *)((&(A_shared[((((((int)threadIdx.y) & 1) * 2560) + (ax0_0 * 640)) + (k_0_1 * 16))])) + (((((int)threadIdx.x) & 15) * 40) + ((((int)threadIdx.x) >> 4) * 8))))
          );
          asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];\n"
            : "=r"(((unsigned *)(A_shared_warp + (ax0_0 * 8)))[0]), "=r"(((unsigned *)(A_shared_warp + (ax0_0 * 8)))[1]), "=r"(((unsigned *)(A_shared_warp + (ax0_0 * 8)))[2]), "=r"(((unsigned *)(A_shared_warp + (ax0_0 * 8)))[3])
            : "r"(addr)
          );
        }
      }
      
      for (int ax0_0_1 = 0; ax0_0_1 < 2; ++ax0_0_1) {
        {
          unsigned int addr;
          asm volatile(
            "{ .reg .u64 addr; cvta.to.shared.u64 addr, %1; cvt.u32.u64 %0, addr; }\n"
            : "=r"(addr)
            : "l"((void *)((&(B_shared[((((((int)threadIdx.y) >> 1) * 1280) + (ax0_0_1 * 640)) + (k_0_1 * 16))])) + ((((((int)threadIdx.x) >> 4) * 320) + ((((int)threadIdx.x) & 7) * 40)) + (((((int)threadIdx.x) & 15) >> 3) * 8))))
          );
          asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];\n"
            : "=r"(((unsigned *)(B_shared_warp + (ax0_0_1 * 8)))[0]), "=r"(((unsigned *)(B_shared_warp + (ax0_0_1 * 8)))[1]), "=r"(((unsigned *)(B_shared_warp + (ax0_0_1 * 8)))[2]), "=r"(((unsigned *)(B_shared_warp + (ax0_0_1 * 8)))[3])
            : "r"(addr)
          );
        }
      }
          
      for (int i_0_3 = 0; i_0_3 < 4; ++i_0_3) {
        for (int j_0_4 = 0; j_0_4 < 2; ++j_0_4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
          {
            asm volatile(
              "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
              "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
              :  "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[0]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[1]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[2]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[3])
              : "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[0]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[1]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8)))[0]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[0]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[1]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[2]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[3]));
          }

          {
            asm volatile(
              "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
              "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
              :  "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[0]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[1]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[2]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[3])
              : "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[0]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[1]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8 + 4)))[0]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[0]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[1]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[2]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[3]));
          }

          {
            asm volatile(
              "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
              "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
              :  "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[0]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[1]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[2]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[3])
              : "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[2]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[3]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8)))[1]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[0]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[1]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[2]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[3]));
          }

          {
            asm volatile(
              "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
              "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
              :  "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[0]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[1]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[2]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[3])
              : "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[2]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[3]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8 + 4)))[1]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[0]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[1]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[2]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8) + 4)))[3]));
          }
#else
          {
            asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
              :  "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[0]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[1]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[2]), "=f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[3])
              : "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[0]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[1]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[2]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[3]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8)))[0]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8)))[1]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[0]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[1]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[2]), "f"(((float *)(C_warp + ((i_0_3 * 16) + (j_0_4 * 8))))[3]));
          }

          {
            asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
              :  "=f"(((float *)(C_warp + (((i_0_3 * 16) + (j_0_4 * 8)) + 4)))[0]), "=f"(((float *)(C_warp + (((i_0_3 * 16) + (j_0_4 * 8)) + 4)))[1]), "=f"(((float *)(C_warp + (((i_0_3 * 16) + (j_0_4 * 8)) + 4)))[2]), "=f"(((float *)(C_warp + (((i_0_3 * 16) + (j_0_4 * 8)) + 4)))[3])
              : "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[0]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[1]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[2]), "r"(((unsigned *)(A_shared_warp + (i_0_3 * 8)))[3]), "r"(((unsigned *)(B_shared_warp + ((j_0_4 * 8) + 4)))[0]), "r"(((unsigned *)(B_shared_warp + ((j_0_4 * 8) + 4)))[1]), "f"(((float *)(C_warp + (((i_0_3 * 16) + (j_0_4 * 8)) + 4)))[0]), "f"(((float *)(C_warp + (((i_0_3 * 16) + (j_0_4 * 8)) + 4)))[1]), "f"(((float *)(C_warp + (((i_0_3 * 16) + (j_0_4 * 8)) + 4)))[2]), "f"(((float *)(C_warp + (((i_0_3 * 16) + (j_0_4 * 8)) + 4)))[3]));
          }
#endif
        }
      }
    }
  }
    
// Haotian: Here (May 29 11:46AM PST)
// TODO: Shang: Hoist loop invariance.
  for (int ax0_0_2 = 0; ax0_0_2 < 4; ++ax0_0_2) {
    for (int ax1_0 = 0; ax1_0 < 2; ++ax1_0) {
      for (int local_id = 0; local_id < 8; ++local_id) {
        int row_offset = (((int)blockIdx_y) / j_factors1) * 128 + (threadIdx.y % 2) * 64 + ax0_0_2 * 16 + (local_id % 4) / 2 * 8 + ((int)threadIdx.x) / 4;
        if (row_offset < M)
        {
          store_accum_value(C_ptr + ax1_0 * 16 + static_cast<int64_t>(row_offset) * OC + (local_id / 4) * 8 + local_id % 2, C_warp[(ax0_0_2 * 16) + (ax1_0 * 8) + local_id]);
        }
      }
    }
  }
}

// Dequantization to fp16/bf16
// kernel
// Source - https://github.com/compressa-ai/AutoAWQ/blob/6673333456b8871522b11a7fb110de612edfdf95/awq_cuda/quantization/gemm_cuda_gen.cu#L32C1-L32C1
template <typename scalar_t>
__global__ void __launch_bounds__(64) cutlass_dequantize_weights(int* __restrict__ B, // 4096x64    4096 rows    64 cols
                                                         scalar_t* __restrict__ scaling_factors,  // 32x512   32 rows    512 cols
                                                         int* __restrict__ zeros,  // 32x64    32 rows     64 cols
                                                         scalar_t* __restrict__ C, // 4096x512    4096 rows    512 cols
                                                         int G,
                                                         int in_c,
                                                         int out_c)
{
  if (blockIdx.z > 0) {
    B = B + blockIdx.z * in_c * out_c / 8;
    scaling_factors = scaling_factors + blockIdx.z * in_c * out_c / G;
    zeros = zeros + blockIdx.z * in_c * out_c / G / 8;
    C = C + blockIdx.z * in_c * out_c;
  }
  int j_factors1 = 4;
  int row_stride2 = 4;
  int split_k_iters = 1;
  scalar_t B_shared[32 * (128 + 8)];

  scalar_t* B_shared_ptr2 = B_shared;

  scalar_t B_shared_warp[32];
  int OC = 512;

  int N = blockDim.x * gridDim.x;  // 2
  int col = (blockIdx.x * blockDim.x + threadIdx.x);
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int index1 = 8 * col + 8 * row * N;  // + i (<8)
  scalar_t* C_ptr2 = C + index1;

  int index2 = col + row * N;
  int* B_ptr2 = B + index2;

  int index3 = col + (int)(row / G) * N;
  int* zeros_ptr2 = zeros + index3;
  int index4 = 8 * col + (int)(row / G) * N * 8;  // + i (<8)
  scalar_t* scaling_factors_ptr2 = scaling_factors + index4;


    uint32_t zeros_loaded = *(uint32_t*)(zeros_ptr2);
    uint4 B_loaded_zero = dequantize_s4_to_x2<scalar_t>(zeros_loaded);
    uint4 B_loaded_scale = *(uint4*)(scaling_factors_ptr2);
int j=0;

      uint32_t B_loaded = *(uint32_t*)(B_ptr2 + j);
      uint4 B_loaded_values = dequantize_s4_to_x2<scalar_t>(B_loaded);
      apply_zero_and_scale<scalar_t>(B_loaded_values, B_loaded_scale, B_loaded_zero);

      *(uint4*)(B_shared_ptr2 + j) = B_loaded_values;

  for (int i=0; i<8; ++i) {
    *(C_ptr2 + i) = B_shared[i];
  }
}

template<int N, typename output_t>
__global__ void __launch_bounds__(64) cutlass_group_gemm_forward_4bit_cuda_m16nXk32(
  int G,
  int split_k_iters,
  half* __restrict__ A,
  int* __restrict__ B,
  half* __restrict__ scaling_factors,
  int* __restrict__ zeros,
  const float* __restrict__ topk_weights,
  const int* __restrict__ sorted_token_ids_ptr,
  const int* __restrict__ expert_ids_ptr,
  const int* __restrict__ num_tokens_post_padded,
  const int num_valid_tokens,
  const int top_k,
  const int expert_num,
  int pad_M,
  int M,
  int IC,
  int OC,
  output_t* __restrict__ C)
{
  // Only support matrix n = 64 or 128
  assert(N == 64 || N == 128);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  assert(false);
#else
  int num_tokens = *num_tokens_post_padded;
  int j_factors1 = ((OC + N - 1) / N);
  int blockIdx_x = 0;
  int blockIdx_y = blockIdx.x % ((pad_M + 16 - 1) / 16 * j_factors1);
  int blockIdx_z = blockIdx.x / ((pad_M + 16 - 1) / 16 * j_factors1);
  int block = blockIdx_y / j_factors1;
  if (block * 16 >= num_tokens) return;

  static constexpr uint32_t ZERO = 0x0;
  float C_warp[32];
  __shared__ half A_shared[16 * (32 + 8)];
  __shared__ half B_shared[32 * (N + 8)];

  __shared__ half scaling_factors_shared[N];
  __shared__ half zeros_shared[N];

  half A_shared_warp[8];
  half B_shared_warp[N / 4];
  for (int j_0_4_init = 0; j_0_4_init < N / 32; ++j_0_4_init) {
    for (int i = 0; i < 8; ++i) {
      C_warp[(j_0_4_init * 8) + i] = 0.0;
    }
  }

  static constexpr int row_stride_warp = 32 * 8 / 32;
  static constexpr int row_stride = 2 * 32 * 8 / N;
  bool ld_zero_flag = (threadIdx.y * 32 + threadIdx.x) * 8 < N;
  // TODO: Haotian: blockIdx_y / j_factors1 in A loading to support bsz > 16

  int row = (block * 16 + threadIdx.y * row_stride_warp + threadIdx.x * 8 / 32);
  int token_id = sorted_token_ids_ptr[row];
  bool ld_A_flag = (token_id < num_valid_tokens);
  half* A_ptr = A + token_id / top_k * IC + (((int)threadIdx.x) % (32 / 8)) * 8;

  int expert_id = expert_ids_ptr[block];
  B = B + OC * IC / 8 * expert_id;
  scaling_factors = scaling_factors + OC * IC / G * expert_id;
  zeros = zeros + OC * IC / G / 8 * expert_id;

  int* B_ptr = B
            + ((int)threadIdx.y) * (OC / 8) * (256 / N)
            + (((int)threadIdx.x) / (N / 8)) * (OC / 8)
            + (((int)blockIdx_y) % j_factors1) * (N / 8)
            + (((int)threadIdx.x) % (N / 8)) * 1;
  // Why * 1 in the above line?

  half* A_shared_ptr = A_shared
                    + ((int)threadIdx.y) * row_stride_warp * (32 + 8)
                    + (((int)threadIdx.x) / (32 / 8)) * (32 + 8)
                    + (((int)threadIdx.x) % (32 / 8) ) * 8;

  half* B_shared_ptr = B_shared
                    + ((int)threadIdx.y) * (row_stride / 2) * (N + 8)
                    + (((int)threadIdx.x) / (N / 8)) * (N + 8)
                    + (((int)threadIdx.x) % (N / 8)) * 8;

  int* zeros_ptr = zeros
                + (((int)blockIdx_y) % j_factors1) * (N / 8)
                + ((int)threadIdx.x) % (N / 8);

  half* scaling_factors_ptr = scaling_factors
                            + (((int)blockIdx_y) % j_factors1) * N
                            + (((int)threadIdx.x) % (N / 8)) * 8;

  output_t* C_ptr = C
              + static_cast<long long>(blockIdx_z) * M * OC * expert_num  // blockIdz.x -> split_k dim
              + (((int)blockIdx_y) % j_factors1) * N
              + ((int)threadIdx.y) * (N / 2)
              + (((int)threadIdx.x) % 4) * 2;

  // preload s.f. and zeros
  int k_bound = (IC / 32 + split_k_iters - 1) / split_k_iters;
  if ((k_bound - 1) * split_k_iters * 32 + blockIdx_z * 32 >= IC) k_bound -= 1;
  for (int _k_0_0 = 0; _k_0_0 < k_bound; ++_k_0_0) {
    int k_0_0 = _k_0_0 * split_k_iters + blockIdx_z;
    __syncthreads();
    // TODO: Haotian: blockIdx_y / j_factors1 in A loading to support bsz > 16
    if (ld_A_flag)
    {
      *(uint4*)(A_shared_ptr) = *(uint4*)(A_ptr + (k_0_0 * 32));
    }
    else
    {
      *(uint4*)(A_shared_ptr) = make_uint4(0, 0, 0, 0);
    }

    uint32_t zeros_loaded = *(uint32_t*)(zeros_ptr + k_0_0 * 32 / G * (OC / 8));
    uint4 B_loaded_zero = dequantize_s4_to_fp16x2(zeros_loaded);
    uint4 B_loaded_scale = *(uint4*)(scaling_factors_ptr + k_0_0 * 32 / G * (OC));

    int* B_ptr_local = B_ptr + k_0_0 * 32 * (OC / 8);

    for (int ax0_ax1_fused_0 = 0; ax0_ax1_fused_0 < N / 16; ++ax0_ax1_fused_0) {

      uint32_t B_loaded = *(uint32_t*)(B_ptr_local + ax0_ax1_fused_0 * row_stride * (OC / 8));
      uint4 B_loaded_fp16 = dequantize_s4_to_fp16x2(B_loaded);

      // TODO (Haotian): can save 4 assembly instructions if sormulate as deq = q * scale - zero * scale.
      asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(B_loaded_fp16.x) : "r"(B_loaded_fp16.x), "r"(B_loaded_zero.x));
      asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(B_loaded_fp16.x) : "r"(B_loaded_fp16.x), "r"(B_loaded_scale.x), "r"(ZERO));
      asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(B_loaded_fp16.y) : "r"(B_loaded_fp16.y), "r"(B_loaded_zero.y));
      asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(B_loaded_fp16.y) : "r"(B_loaded_fp16.y), "r"(B_loaded_scale.y), "r"(ZERO));
      asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(B_loaded_fp16.z) : "r"(B_loaded_fp16.z), "r"(B_loaded_zero.z));
      asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(B_loaded_fp16.z) : "r"(B_loaded_fp16.z), "r"(B_loaded_scale.z), "r"(ZERO));
      asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(B_loaded_fp16.w) : "r"(B_loaded_fp16.w), "r"(B_loaded_zero.w));
      asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(B_loaded_fp16.w) : "r"(B_loaded_fp16.w), "r"(B_loaded_scale.w), "r"(ZERO));

      // write back
      *(uint4*)(B_shared_ptr + ax0_ax1_fused_0 * row_stride * (N + 8)) = B_loaded_fp16;
    }
    __syncthreads();

    for (int k_0_1 = 0; k_0_1 < 2; ++k_0_1) {
      {
        unsigned int addr;
        asm volatile(
          "{ .reg .u64 addr; cvta.to.shared.u64 addr, %1; cvt.u32.u64 %0, addr; }\n"
          : "=r"(addr)
          : "l"((void *)((&(A_shared[(k_0_1 * 16)])) + (((((int)threadIdx.x) & 15) * 40) + ((((int)threadIdx.x) >> 4) * 8))))
        );


        asm volatile(
          "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
          "{%0, %1, %2, %3}, [%4];\n"
          : "=r"(((unsigned *)(A_shared_warp + 0))[0]), "=r"(((unsigned *)(A_shared_warp + 0))[1]), "=r"(((unsigned *)(A_shared_warp + 0))[2]), "=r"(((unsigned *)(A_shared_warp + 0))[3])
          : "r"(addr)
        );
      }

      for (int ax1_0 = 0; ax1_0 < N / 32; ++ax1_0) {
        {
          unsigned int addr;
          asm volatile(
            "{ .reg .u64 addr; cvta.to.shared.u64 addr, %1; cvt.u32.u64 %0, addr; }\n"
            : "=r"(addr)
            : "l"((void *)((&(B_shared[(((k_0_1 * (N * 16 + 128)) + (((int)threadIdx.y) * (N / 2))) + (ax1_0 * 16))])) + (((((int)threadIdx.x) & 15) * (N + 8)) + ((((int)threadIdx.x) >> 4) * 8))))
          );
          asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
            "{%0, %1, %2, %3}, [%4];\n"
            : "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[0]), "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[1]), "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[2]), "=r"(((unsigned *)(B_shared_warp + (ax1_0 * 8)))[3])
            : "r"(addr)
          );
        }
      }
      for (int j_0_4 = 0; j_0_4 < N / 32; ++j_0_4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        {
          asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
            :  "=f"(((float *)(C_warp + (j_0_4 * 8)))[0]), "=f"(((float *)(C_warp + (j_0_4 * 8)))[1]), "=f"(((float *)(C_warp + (j_0_4 * 8)))[2]), "=f"(((float *)(C_warp + (j_0_4 * 8)))[3])
            : "r"(((unsigned *)(A_shared_warp + 0))[0]), "r"(((unsigned *)(A_shared_warp + 0))[1]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8)))[0]), "f"(((float *)(C_warp + (j_0_4 * 8)))[0]), "f"(((float *)(C_warp + (j_0_4 * 8)))[1]), "f"(((float *)(C_warp + (j_0_4 * 8)))[2]), "f"(((float *)(C_warp + (j_0_4 * 8)))[3]));
        }

        {
          asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
            :  "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[0]), "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[1]), "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[2]), "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[3])
            : "r"(((unsigned *)(A_shared_warp + 0))[0]), "r"(((unsigned *)(A_shared_warp + 0))[1]), "r"(((unsigned *)(B_shared_warp + ((j_0_4 * 8) + 4)))[0]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[0]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[1]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[2]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[3]));
        }

        {
          asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
            :  "=f"(((float *)(C_warp + (j_0_4 * 8)))[0]), "=f"(((float *)(C_warp + (j_0_4 * 8)))[1]), "=f"(((float *)(C_warp + (j_0_4 * 8)))[2]), "=f"(((float *)(C_warp + (j_0_4 * 8)))[3])
            : "r"(((unsigned *)(A_shared_warp + 0))[2]), "r"(((unsigned *)(A_shared_warp + 0))[3]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8)))[1]), "f"(((float *)(C_warp + (j_0_4 * 8)))[0]), "f"(((float *)(C_warp + (j_0_4 * 8)))[1]), "f"(((float *)(C_warp + (j_0_4 * 8)))[2]), "f"(((float *)(C_warp + (j_0_4 * 8)))[3]));
        }

        {
          asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
            "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
            :  "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[0]), "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[1]), "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[2]), "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[3])
            : "r"(((unsigned *)(A_shared_warp + 0))[2]), "r"(((unsigned *)(A_shared_warp + 0))[3]), "r"(((unsigned *)(B_shared_warp + ((j_0_4 * 8) + 4)))[1]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[0]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[1]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[2]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[3]));
        }
#else
        {
          asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            :  "=f"(((float *)(C_warp + (j_0_4 * 8)))[0]), "=f"(((float *)(C_warp + (j_0_4 * 8)))[1]), "=f"(((float *)(C_warp + (j_0_4 * 8)))[2]), "=f"(((float *)(C_warp + (j_0_4 * 8)))[3])
            : "r"(((unsigned *)(A_shared_warp + 0))[0]), "r"(((unsigned *)(A_shared_warp + 0))[1]), "r"(((unsigned *)(A_shared_warp + 0))[2]), "r"(((unsigned *)(A_shared_warp + 0))[3]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8)))[0]), "r"(((unsigned *)(B_shared_warp + (j_0_4 * 8)))[1]), "f"(((float *)(C_warp + (j_0_4 * 8)))[0]), "f"(((float *)(C_warp + (j_0_4 * 8)))[1]), "f"(((float *)(C_warp + (j_0_4 * 8)))[2]), "f"(((float *)(C_warp + (j_0_4 * 8)))[3]));
        }

        {
          asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            :  "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[0]), "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[1]), "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[2]), "=f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[3])
            : "r"(((unsigned *)(A_shared_warp + 0))[0]), "r"(((unsigned *)(A_shared_warp + 0))[1]), "r"(((unsigned *)(A_shared_warp + 0))[2]), "r"(((unsigned *)(A_shared_warp + 0))[3]), "r"(((unsigned *)(B_shared_warp + ((j_0_4 * 8) + 4)))[0]), "r"(((unsigned *)(B_shared_warp + ((j_0_4 * 8) + 4)))[1]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[0]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[1]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[2]), "f"(((float *)(C_warp + ((j_0_4 * 8) + 4)))[3]));
        }

#endif
      }
    }
  }

// TODO: Shang: Hoist loop invariance.
  for (int ax1_0_1 = 0; ax1_0_1 < N / 32; ++ax1_0_1) {
    for (int local_id = 0; local_id < 8; ++local_id) {
      int row_offset = block * 16 + ((int)threadIdx.x) / 4 + (local_id % 4) / 2 * 8;
      int token_id = sorted_token_ids_ptr[row_offset];
      if (token_id < num_valid_tokens)
      {
        float value = C_warp[(ax1_0_1 * 8) + local_id];
        if (topk_weights) {
            value = value * topk_weights[token_id];
        }
        store_accum_value(C_ptr + ax1_0_1 * 16 + static_cast<int64_t>(token_id) * OC + (local_id / 4) * 8 + local_id % 2, value);
      }
    }
  }
#endif
}


torch::Tensor grouped_gemm_forward(
    torch::Tensor _in_feats,
    torch::Tensor _kernel,
    torch::Tensor _scaling_factors,
    torch::Tensor _zeros,
    torch::Tensor _topk_weights,
    torch::Tensor _sorted_token_ids_ptr,
    torch::Tensor _expert_ids_ptr,
    torch::Tensor _num_tokens_post_padded,
    bool mul_weights,
    int split_k_iters)
{
    int num_in_feats = _in_feats.size(0);
    int pad_num_in_feats = _sorted_token_ids_ptr.size(0);
    int num_in_channels = _in_feats.size(2);
    const at::cuda::OptionalCUDAGuard device_guard(device_of(_in_feats));

    // Keep the grouped split-K partials wide for the same reason as
    // gemmv2_forward_cuda: the reduction must round only once.
    auto options = torch::TensorOptions().dtype(at::kFloat).device(_in_feats.device());
    int num_experts = _topk_weights.size(1);
    int top_k = num_experts / _in_feats.size(1);
    int group_size = num_in_channels / _scaling_factors.size(1);

    at::Tensor _out_feats = torch::empty({split_k_iters, num_in_feats, _topk_weights.size(1), _kernel.size(2) * 8}, options);
    int num_out_channels = _out_feats.size(-1);

    auto in_feats = reinterpret_cast<half*>(_in_feats.data_ptr<at::Half>());
    auto kernel = reinterpret_cast<int*>(_kernel.data_ptr<int>());
    auto out_feats = _out_feats.data_ptr<float>();
    auto scaling_factors = reinterpret_cast<half*>(_scaling_factors.data_ptr<at::Half>());
    auto zeros = reinterpret_cast<int*>(_zeros.data_ptr<int>());
    auto topk_weights = mul_weights ? reinterpret_cast<float*>(_topk_weights.data_ptr()) : nullptr;
    auto sorted_token_ids_ptr = reinterpret_cast<int*>(_sorted_token_ids_ptr.data_ptr());
    auto expert_ids_ptr = reinterpret_cast<int*>(_expert_ids_ptr.data_ptr());
    auto num_tokens_post_padded = reinterpret_cast<int*>(_num_tokens_post_padded.data_ptr());

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (num_out_channels % 128 == 0)
    {
        int j_factors1 = num_out_channels / 128 / 1;
        dim3 num_blocks((pad_num_in_feats + 16 - 1) / 16 * j_factors1 * split_k_iters);
        // threadIdx.x: 32
        // threadIdx.y: i_factors[2] * j_factors[2]
        dim3 threads_per_block(32, 2);
        cutlass_group_gemm_forward_4bit_cuda_m16nXk32<128, float><<<num_blocks, threads_per_block, 0, stream>>>(
            group_size, split_k_iters, in_feats, kernel, scaling_factors, zeros,
            topk_weights, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded,
            _topk_weights.numel(), top_k, num_experts, pad_num_in_feats,
            num_in_feats, num_in_channels, num_out_channels, out_feats);
    }
    else if (num_out_channels % 64 == 0)
    {
        int j_factors1 = num_out_channels / 64 / 1;
        dim3 num_blocks((pad_num_in_feats + 16 - 1) / 16 * j_factors1 * split_k_iters);

        // threadIdx.x: 32
        // threadIdx.y: i_factors[2] * j_factors[2]
        dim3 threads_per_block(32, 2);
        cutlass_group_gemm_forward_4bit_cuda_m16nXk32<64, float><<<num_blocks, threads_per_block, 0, stream>>>(
            group_size, split_k_iters, in_feats, kernel, scaling_factors, zeros,
            topk_weights, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded,
            _topk_weights.numel(), top_k, num_experts, pad_num_in_feats,
            num_in_feats, num_in_channels, num_out_channels, out_feats);
    }
    return _out_feats.sum(0).to(_in_feats.scalar_type());
}

// Dequantization to fp16
// Source - https://github.com/compressa-ai/AutoAWQ/blob/6673333456b8871522b11a7fb110de612edfdf95/awq_cuda/quantization/gemm_cuda_gen.cu#L935C1-L987C2
torch::Tensor dequantize_weights_cuda(
    torch::Tensor _kernel,
    torch::Tensor _scaling_factors,
    torch::Tensor _zeros,
    int split_k_iters,
    int thx,
    int thy,
    bool dbg)
{
    int in_c = _kernel.dim() == 2 ? _kernel.size(0) : _kernel.size(1);
    int qout_c = _kernel.dim() == 2 ? _kernel.size(1) : _kernel.size(2);
    int num_experts = _kernel.dim() == 2 ? 1 : _kernel.size(0);
    int out_c = qout_c * 8;
    int G = in_c / (_kernel.dim() == 2 ? _scaling_factors.size(0) : _scaling_factors.size(1));
    TORCH_CHECK(_kernel.is_cuda(), "AWQ dequantize expects CUDA packed weights.");
    TORCH_CHECK(_scaling_factors.is_cuda(), "AWQ dequantize expects CUDA scales.");
    TORCH_CHECK(_zeros.is_cuda(), "AWQ dequantize expects CUDA zero-points.");
    TORCH_CHECK(_kernel.scalar_type() == at::kInt, "AWQ dequantize packed weights must be int32.");
    TORCH_CHECK(_zeros.scalar_type() == at::kInt, "AWQ dequantize packed zero-points must be int32.");
    TORCH_CHECK(
        _scaling_factors.scalar_type() == at::kHalf || _scaling_factors.scalar_type() == at::kBFloat16,
        "AWQ dequantize only supports float16 and bfloat16 scales."
    );

    int x_thread = thx;
    int y_thread = thy;

    int x_blocks = 1;
    int y_blocks = 1;
    if (thx==0) {
      x_thread = qout_c;
    }
    if (thy==0) {
      y_thread = in_c;
    }
    int dbg_ = true;
    if (thx==0 && thy==0) {
      dbg_ = false;
      x_thread = 8;
      y_thread = 8;
      x_blocks = (int)(qout_c / 8);
      y_blocks = (int)(in_c / 8);
    }
    dbg = dbg && dbg_;

    const at::cuda::OptionalCUDAGuard device_guard(device_of(_scaling_factors));
    // Launch on the caller's current stream. The default stream is not ordered
    // against a nonblocking PyTorch side stream, so a forward/backward running
    // there could consume the dequantized weight (or race its reads) before
    // this kernel finished.
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

	    auto options = torch::TensorOptions().dtype(_scaling_factors.dtype()).device(_scaling_factors.device());
	    at::Tensor _de_kernel;
    if (num_experts == 1) {
      _de_kernel = torch::empty({in_c, out_c}, options);
    } else {
      _de_kernel = torch::empty({num_experts, in_c, out_c}, options);
    }

	    auto kernel = reinterpret_cast<int*>(_kernel.data_ptr<int>());
	    auto zeros = reinterpret_cast<int*>(_zeros.data_ptr<int>());

	    dim3 num_blocks(x_blocks, y_blocks, num_experts);
	    dim3 threads_per_block(x_thread, y_thread);  //  col, row 64x4096
        if (_scaling_factors.scalar_type() == at::kBFloat16)
        {
          validate_bf16_device(_scaling_factors.device());
          auto de_kernel = reinterpret_cast<nv_bfloat16*>(_de_kernel.data_ptr<at::BFloat16>());
          auto scaling_factors = reinterpret_cast<nv_bfloat16*>(_scaling_factors.data_ptr<at::BFloat16>());
          cutlass_dequantize_weights<nv_bfloat16><<<num_blocks, threads_per_block, 0, stream>>>(kernel, scaling_factors, zeros, de_kernel, G, in_c, out_c);
        }
        else
        {
          auto de_kernel = reinterpret_cast<half*>(_de_kernel.data_ptr<at::Half>());
          auto scaling_factors = reinterpret_cast<half*>(_scaling_factors.data_ptr<at::Half>());
          cutlass_dequantize_weights<half><<<num_blocks, threads_per_block, 0, stream>>>(kernel, scaling_factors, zeros, de_kernel, G, in_c, out_c);
        }

	    return _de_kernel;
}

// in_feats: M, IC [float16]
// kernel: IC, OC // 8 [int32] -> cast to IC, OC [uint4b]
// scaling_factors: IC // G, OC [float16]
// zeros: IC // G, OC // 8 [int32] -> cast to IC // G, OC [uint4b]
// assume that batch_size < 16 for now

torch::Tensor gemmv2_forward_cuda(
    torch::Tensor _in_feats,
    torch::Tensor _kernel,
    torch::Tensor _scaling_factors,
    torch::Tensor _zeros,
    int group_size,
    int split_k_iters,
    bool fp32_output,
    const std::optional<torch::Tensor>& _bias)
{
    // Validate the flattened GEMV ABI before allocating or launching. The
    // caller handles empty batches because this kernel requires M > 0.
    TORCH_CHECK(_in_feats.is_cuda() && _kernel.is_cuda() &&
                    _scaling_factors.is_cuda() && _zeros.is_cuda(),
                "AWQ GEMMV2 expects all tensors on CUDA.");
    TORCH_CHECK(_in_feats.dim() == 2 && _kernel.dim() == 2 &&
                    _scaling_factors.dim() == 2 && _zeros.dim() == 2,
                "AWQ GEMMV2 expects 2D input, weights, scales, and zero-points.");
    TORCH_CHECK(_in_feats.is_contiguous() && _kernel.is_contiguous() &&
                    _scaling_factors.is_contiguous() && _zeros.is_contiguous(),
                "AWQ GEMMV2 expects contiguous input, weights, scales, and zero-points.");
    TORCH_CHECK(_in_feats.scalar_type() == at::kHalf &&
                    _scaling_factors.scalar_type() == at::kHalf,
                "AWQ GEMMV2 only supports float16 input activations and scales.");
    TORCH_CHECK(_kernel.scalar_type() == at::kInt && _zeros.scalar_type() == at::kInt,
                "AWQ GEMMV2 packed weights and zero-points must be int32.");
    TORCH_CHECK(_in_feats.device() == _kernel.device() &&
                    _in_feats.device() == _scaling_factors.device() &&
                    _in_feats.device() == _zeros.device(),
                "AWQ GEMMV2 tensors must be on the same CUDA device.");
    TORCH_CHECK(group_size == 64 || group_size == 128,
                "AWQ GEMMV2 supports group_size 64 or 128.");
    TORCH_CHECK(split_k_iters > 0, "AWQ GEMMV2 split_k_iters must be positive.");

    int num_in_feats = _in_feats.size(0);
    int num_in_channels = _in_feats.size(1);
    int num_out_channels = _kernel.size(0);
    TORCH_CHECK(num_in_feats > 0, "AWQ GEMMV2 does not support zero-row launches.");
    TORCH_CHECK(num_in_channels > 0 && num_in_channels % 8 == 0 &&
                    num_in_channels % group_size == 0,
                "AWQ GEMMV2 input channels must be divisible by 8 and group_size.");
    TORCH_CHECK(num_out_channels > 0 && num_out_channels % 64 == 0,
                "AWQ GEMMV2 output channels must be a positive multiple of 64.");
    TORCH_CHECK(_kernel.size(1) == num_in_channels / 8,
                "AWQ GEMMV2 packed weight shape does not match input channels.");
    const int num_groups = num_in_channels / group_size;
    const int group_alignment = group_size == 64 ? 2 : 1;
    const int packed_groups_unaligned = (num_groups + 8 - 1) / 8;
    const int packed_groups = (packed_groups_unaligned + group_alignment - 1) /
                              group_alignment * group_alignment;
    TORCH_CHECK(_zeros.size(0) == num_out_channels &&
                    _zeros.size(1) == packed_groups,
                "AWQ GEMMV2 packed zero-point shape does not match input channels.");
    TORCH_CHECK(_scaling_factors.size(0) == num_out_channels &&
                    _scaling_factors.size(1) == packed_groups * 8,
                "AWQ GEMMV2 scale shape does not match input channels.");
    const void* bias = nullptr;
    bool bias_is_float = false;
    if (_bias.has_value()) {
      const torch::Tensor& bias_tensor = *_bias;
      TORCH_CHECK(bias_tensor.is_cuda() &&
                      bias_tensor.device() == _in_feats.device(),
                  "AWQ GEMMV2 bias must be on the same CUDA device.");
      TORCH_CHECK(bias_tensor.dim() == 1 &&
                      bias_tensor.size(0) == num_out_channels,
                  "AWQ GEMMV2 bias must be a 1D tensor of length n.");
      TORCH_CHECK(bias_tensor.is_contiguous(),
                  "AWQ GEMMV2 bias must be contiguous.");
      TORCH_CHECK(bias_tensor.scalar_type() == at::kHalf ||
                      bias_tensor.scalar_type() == at::kFloat,
                  "AWQ GEMMV2 bias must be float16 or float32.");
      bias_is_float = bias_tensor.scalar_type() == at::kFloat;
      bias = bias_is_float
                 ? static_cast<const void*>(bias_tensor.data_ptr<float>())
                 : static_cast<const void*>(bias_tensor.data_ptr<at::Half>());
    }
    // Follow the input tensor's device even when it is not the current device.
    const at::cuda::OptionalCUDAGuard device_guard(device_of(_in_feats));

    auto in_feats = reinterpret_cast<half*>(_in_feats.data_ptr<at::Half>());
    auto kernel = reinterpret_cast<int*>(_kernel.data_ptr<int>());
    auto scaling_factors = reinterpret_cast<half*>(_scaling_factors.data_ptr<at::Half>());
    auto zeros = reinterpret_cast<int*>(_zeros.data_ptr<int>());

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const at::ScalarType output_dtype = fp32_output ? at::kFloat : _in_feats.scalar_type();
    // Split-K partials stay in FP32: rounding each partial to FP16 before the
    // reduction overflows above 65504 and costs an extra rounding. The result
    // is rounded exactly once, after the split-K sum (and any caller bias).
    auto options = torch::TensorOptions().dtype(at::kFloat).device(_in_feats.device());
    const int64_t chunk_rows = awq_chunk_rows(
        num_in_feats, num_out_channels, split_k_iters,
        static_cast<int64_t>(sizeof(float)), kAwqGemv2RowTile);

    auto launch_chunk = [&](int rows, half* a, float* c) {
      int j_factors1 = num_out_channels / 64 / 1;
      dim3 num_blocks((rows + 128 - 1) / 128 * j_factors1 * split_k_iters);
      dim3 threads_per_block(32, 4);
      if (group_size == 128)
      {
        cutlass_gemmv2_forward_4bit_cuda_m128n64k32<128, float><<<num_blocks, threads_per_block, 0, stream>>>(
          split_k_iters, a, kernel, scaling_factors, zeros, rows, num_in_channels, num_out_channels, c);
      }
      else if (group_size == 64)
      {
        cutlass_gemmv2_forward_4bit_cuda_m128n64k32<64, float><<<num_blocks, threads_per_block, 0, stream>>>(
          split_k_iters, a, kernel, scaling_factors, zeros, rows, num_in_channels, num_out_channels, c);
      }
      else
      {
        throw std::invalid_argument("Group size temporarily not supported.");
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (chunk_rows >= num_in_feats)
    {
      at::Tensor partials = torch::empty({split_k_iters, num_in_feats, num_out_channels}, options);
      launch_chunk(num_in_feats, in_feats, partials.data_ptr<float>());
      return maybe_reduce_splitk_fp32_to_output(
          partials, output_dtype, true, bias, bias_is_float);
    }

    auto result_options = torch::TensorOptions().dtype(output_dtype).device(_in_feats.device());
    at::Tensor result = torch::empty({num_in_feats, num_out_channels}, result_options);
    for (int64_t start = 0; start < num_in_feats; start += chunk_rows)
    {
      int rows = static_cast<int>(std::min<int64_t>(chunk_rows, num_in_feats - start));
      at::Tensor partials = torch::empty({split_k_iters, rows, num_out_channels}, options);
      launch_chunk(rows, in_feats + start * num_in_channels, partials.data_ptr<float>());
      at::Tensor out_slice = result.narrow(0, start, rows);
      reduce_splitk_fp32_into(
          partials, out_slice, split_k_iters, bias, bias_is_float);
    }
    return result;
}

// in_feats: M, IC [float16]
// kernel: IC, OC // 8 [int32] -> cast to IC, OC [uint4b]
// scaling_factors: IC // G, OC [float16]
// zeros: IC // G, OC // 8 [int32] -> cast to IC // G, OC [uint4b]
// assume that batch_size < 16 for now

template <typename scalar_t>
scalar_t* tensor_ptr(torch::Tensor& tensor);

template <>
half* tensor_ptr<half>(torch::Tensor& tensor)
{
    return reinterpret_cast<half*>(tensor.data_ptr<at::Half>());
}

template <>
nv_bfloat16* tensor_ptr<nv_bfloat16>(torch::Tensor& tensor)
{
    return reinterpret_cast<nv_bfloat16*>(tensor.data_ptr<at::BFloat16>());
}

static void validate_awq_gemm_args(
    const torch::Tensor& in_feats,
    const torch::Tensor& kernel,
    const torch::Tensor& scaling_factors,
    const torch::Tensor& zeros,
    int group_size,
    int num_out_channels)
{
    TORCH_CHECK(in_feats.is_cuda(), "AWQ GEMM expects CUDA input activations.");
    TORCH_CHECK(kernel.is_cuda(), "AWQ GEMM expects CUDA packed weights.");
    TORCH_CHECK(scaling_factors.is_cuda(), "AWQ GEMM expects CUDA scales.");
    TORCH_CHECK(zeros.is_cuda(), "AWQ GEMM expects CUDA zero-points.");
    TORCH_CHECK(in_feats.is_contiguous(), "AWQ GEMM expects contiguous activations.");
    TORCH_CHECK(kernel.is_contiguous(), "AWQ GEMM expects contiguous packed weights.");
    TORCH_CHECK(scaling_factors.is_contiguous(), "AWQ GEMM expects contiguous scales.");
    TORCH_CHECK(zeros.is_contiguous(), "AWQ GEMM expects contiguous zero-points.");
    TORCH_CHECK(kernel.scalar_type() == at::kInt, "AWQ GEMM packed weights must be int32.");
    TORCH_CHECK(zeros.scalar_type() == at::kInt, "AWQ GEMM packed zero-points must be int32.");
    TORCH_CHECK(
        in_feats.scalar_type() == at::kHalf || in_feats.scalar_type() == at::kBFloat16,
        "AWQ GEMM only supports float16 and bfloat16 activations."
    );
    TORCH_CHECK(
        scaling_factors.scalar_type() == at::kHalf || scaling_factors.scalar_type() == at::kBFloat16,
        "AWQ GEMM only supports float16 and bfloat16 scales."
    );
    TORCH_CHECK(
        in_feats.scalar_type() == scaling_factors.scalar_type(),
        "AWQ GEMM expects activations and scales to share the same dtype before launch."
    );
    TORCH_CHECK(num_out_channels % 64 == 0, "OC is not multiple of cta_N = 64");
    TORCH_CHECK(num_out_channels % 8 == 0, "OC is not multiple of pack_num = 8");
    TORCH_CHECK(group_size % 32 == 0, "Group size should be a multiple of 32");
    TORCH_CHECK(num_out_channels % group_size == 0, "OC is not multiple of Group size");
}

static void validate_bf16_device(torch::Device device)
{
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device.index());
    TORCH_CHECK(prop.major >= 8, "BFloat16 AWQ GEMM requires compute capability >= 8.0.");
}

template <typename scalar_t, typename output_t>
static void launch_awq_gemm_chunk(
    int num_in_feats,
    int num_in_channels,
    int num_out_channels,
    int group_size,
    int split_k_iters,
    scalar_t* in_feats,
    int* kernel,
    scalar_t* scaling_factors,
    int* zeros,
    output_t* out_feats,
    const cudaStream_t stream)
{
    if (num_out_channels % 128 == 0)
    {
        int j_factors1 = num_out_channels / 128 / 1;
        dim3 num_blocks((num_in_feats + 16 - 1) / 16 * j_factors1 * split_k_iters);
        dim3 threads_per_block(32, 2);
        cutlass_gemm_forward_4bit_cuda_m16n128k32<scalar_t, output_t><<<num_blocks, threads_per_block, 0, stream>>>(
            group_size, split_k_iters, in_feats, kernel, scaling_factors, zeros, num_in_feats, num_in_channels, num_out_channels, out_feats);
    }
    else if (num_out_channels % 64 == 0)
    {
        int j_factors1 = num_out_channels / 64 / 1;
        dim3 num_blocks(1 * (num_in_feats + 16 - 1) / 16 * j_factors1 * split_k_iters);
        dim3 threads_per_block(32, 2);
        cutlass_gemm_forward_4bit_cuda_m16n64k32<scalar_t, output_t><<<num_blocks, threads_per_block, 0, stream>>>(
            group_size, split_k_iters, in_feats, kernel, scaling_factors, zeros, num_in_feats, num_in_channels, num_out_channels, out_feats);
    }
}

template <typename scalar_t>
torch::Tensor launch_gemm_forward_cuda(
    torch::Tensor in_feats_tensor,
    torch::Tensor kernel_tensor,
    torch::Tensor scaling_factors_tensor,
    torch::Tensor zeros_tensor,
    int split_k_iters,
    at::ScalarType output_dtype)
{
    int num_in_feats = in_feats_tensor.size(0);
    int num_in_channels = in_feats_tensor.size(1);
    int num_out_channels = kernel_tensor.size(1) * 8;
    int group_size = num_in_channels / scaling_factors_tensor.size(0);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    validate_awq_gemm_args(in_feats_tensor, kernel_tensor, scaling_factors_tensor, zeros_tensor, group_size, num_out_channels);
    if constexpr (std::is_same_v<scalar_t, nv_bfloat16>)
    {
        validate_bf16_device(in_feats_tensor.device());
    }

    auto options = torch::TensorOptions().dtype(in_feats_tensor.scalar_type()).device(in_feats_tensor.device());
    auto in_feats = tensor_ptr<scalar_t>(in_feats_tensor);
    auto kernel = reinterpret_cast<int*>(kernel_tensor.data_ptr<int>());
    auto scaling_factors = tensor_ptr<scalar_t>(scaling_factors_tensor);
    auto zeros = reinterpret_cast<int*>(zeros_tensor.data_ptr<int>());

    const int64_t chunk_rows = awq_chunk_rows(
        num_in_feats, num_out_channels, split_k_iters,
        static_cast<int64_t>(sizeof(scalar_t)), kAwqGemmRowTile);
    if (chunk_rows >= num_in_feats)
    {
        at::Tensor out_feats_tensor = torch::empty({split_k_iters, num_in_feats, num_out_channels}, options);
        launch_awq_gemm_chunk<scalar_t, scalar_t>(
            num_in_feats, num_in_channels, num_out_channels, group_size, split_k_iters,
            in_feats, kernel, scaling_factors, zeros, tensor_ptr<scalar_t>(out_feats_tensor), stream);
        auto result = out_feats_tensor.sum(0);
        return result.scalar_type() == output_dtype ? result : result.to(output_dtype);
    }

    auto result_options = torch::TensorOptions().dtype(output_dtype).device(in_feats_tensor.device());
    at::Tensor result = torch::empty({num_in_feats, num_out_channels}, result_options);
    for (int64_t start = 0; start < num_in_feats; start += chunk_rows)
    {
        int rows = static_cast<int>(std::min<int64_t>(chunk_rows, num_in_feats - start));
        at::Tensor partials = torch::empty({split_k_iters, rows, num_out_channels}, options);
        launch_awq_gemm_chunk<scalar_t, scalar_t>(
            rows, num_in_channels, num_out_channels, group_size, split_k_iters,
            in_feats + start * num_in_channels, kernel, scaling_factors, zeros,
            tensor_ptr<scalar_t>(partials), stream);
        auto reduced = partials.sum(0);
        if (reduced.scalar_type() != output_dtype)
        {
            reduced = reduced.to(output_dtype);
        }
        result.narrow(0, start, rows).copy_(reduced);
    }
    return result;
}

template <typename scalar_t>
torch::Tensor launch_gemm_forward_cuda_fp32_reduce(
    torch::Tensor in_feats_tensor,
    torch::Tensor kernel_tensor,
    torch::Tensor scaling_factors_tensor,
    torch::Tensor zeros_tensor,
    int split_k_iters,
    at::ScalarType output_dtype,
    bool fused_splitk_reduce)
{
    int num_in_feats = in_feats_tensor.size(0);
    int num_in_channels = in_feats_tensor.size(1);
    int num_out_channels = kernel_tensor.size(1) * 8;
    int group_size = num_in_channels / scaling_factors_tensor.size(0);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    validate_awq_gemm_args(in_feats_tensor, kernel_tensor, scaling_factors_tensor, zeros_tensor, group_size, num_out_channels);
    if constexpr (std::is_same_v<scalar_t, nv_bfloat16>)
    {
        validate_bf16_device(in_feats_tensor.device());
    }

    auto in_feats = tensor_ptr<scalar_t>(in_feats_tensor);
    auto kernel = reinterpret_cast<int*>(kernel_tensor.data_ptr<int>());
    auto scaling_factors = tensor_ptr<scalar_t>(scaling_factors_tensor);
    auto zeros = reinterpret_cast<int*>(zeros_tensor.data_ptr<int>());

    auto float_options = torch::TensorOptions().dtype(torch::kFloat32).device(in_feats_tensor.device());
    const int64_t chunk_rows = awq_chunk_rows(
        num_in_feats, num_out_channels, split_k_iters,
        static_cast<int64_t>(sizeof(float)), kAwqGemmRowTile);
    if (chunk_rows >= num_in_feats)
    {
        at::Tensor partials = torch::empty({split_k_iters, num_in_feats, num_out_channels}, float_options);
        launch_awq_gemm_chunk<scalar_t, float>(
            num_in_feats, num_in_channels, num_out_channels, group_size, split_k_iters,
            in_feats, kernel, scaling_factors, zeros, partials.data_ptr<float>(), stream);
        return maybe_reduce_splitk_fp32_to_output(
            partials, output_dtype, fused_splitk_reduce);
    }

    auto result_options = torch::TensorOptions().dtype(output_dtype).device(in_feats_tensor.device());
    at::Tensor result = torch::empty({num_in_feats, num_out_channels}, result_options);
    for (int64_t start = 0; start < num_in_feats; start += chunk_rows)
    {
        int rows = static_cast<int>(std::min<int64_t>(chunk_rows, num_in_feats - start));
        at::Tensor partials = torch::empty({split_k_iters, rows, num_out_channels}, float_options);
        launch_awq_gemm_chunk<scalar_t, float>(
            rows, num_in_channels, num_out_channels, group_size, split_k_iters,
            in_feats + start * num_in_channels, kernel, scaling_factors, zeros,
            partials.data_ptr<float>(), stream);
        at::Tensor out_slice = result.narrow(0, start, rows);
        maybe_reduce_splitk_fp32_into(partials, out_slice, fused_splitk_reduce);
    }
    return result;
}

torch::Tensor gemm_forward_cuda(
    torch::Tensor _in_feats,
    torch::Tensor _kernel,
    torch::Tensor _scaling_factors,
    torch::Tensor _zeros,
    int split_k_iters,
    bool fp32_accum,
    bool fused_splitk_reduce)
{
    if (fp32_accum)
    {
        return gemm_forward_cuda_fp32_reduce(
            _in_feats, _kernel, _scaling_factors, _zeros, split_k_iters, false,
            fused_splitk_reduce);
    }

    const at::cuda::OptionalCUDAGuard device_guard(device_of(_in_feats));
    at::ScalarType output_dtype = _in_feats.scalar_type();
    torch::Tensor in_feats = _in_feats;
    torch::Tensor scaling_factors = _scaling_factors;
    torch::Tensor kernel = _kernel;
    torch::Tensor zeros = _zeros;

    if (in_feats.scalar_type() == at::kBFloat16)
    {
        return launch_gemm_forward_cuda<nv_bfloat16>(in_feats, kernel, scaling_factors, zeros, split_k_iters, output_dtype);
    }
    return launch_gemm_forward_cuda<half>(in_feats, kernel, scaling_factors, zeros, split_k_iters, output_dtype);
}

torch::Tensor gemm_forward_cuda_fp32_reduce(
    torch::Tensor _in_feats,
    torch::Tensor _kernel,
    torch::Tensor _scaling_factors,
    torch::Tensor _zeros,
    int split_k_iters,
    bool fp32_output,
    bool fused_splitk_reduce)
{
    const at::cuda::OptionalCUDAGuard device_guard(device_of(_in_feats));
    // The split-K partials are always float32.  Asking for a float32 result
    // keeps the reduction wide for a caller that has its own float32 epilogue
    // (a bias added before the single visible cast), instead of rounding the
    // sum to the activation dtype here.
    at::ScalarType output_dtype = fp32_output ? at::kFloat : _in_feats.scalar_type();
    torch::Tensor in_feats = _in_feats;
    torch::Tensor scaling_factors = _scaling_factors;
    torch::Tensor kernel = _kernel;
    torch::Tensor zeros = _zeros;

    if (in_feats.scalar_type() == at::kBFloat16)
    {
        return launch_gemm_forward_cuda_fp32_reduce<nv_bfloat16>(
            in_feats, kernel, scaling_factors, zeros, split_k_iters, output_dtype, fused_splitk_reduce);
    }
    return launch_gemm_forward_cuda_fp32_reduce<half>(
        in_feats, kernel, scaling_factors, zeros, split_k_iters, output_dtype, fused_splitk_reduce);
}
