#include <cuda_fp16.h>
#include "quantize.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "hadamard_inner.cuh"

__global__ __launch_bounds__(32)
void cutlass_had_hf_r_128_kernel
(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ pre_scale,
    const half* __restrict__ post_scale,
    const float r_scale
)
{
    // `gridDim.y * 128 * blockIdx.x` is the row offset (rows * cols) and must
    // be computed in 64-bit: rows * cols exceeds 2^32 for large prefill
    // batches (K=4096, M >= 2^20) and the 32-bit product wrapped.
    input_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    output_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    had_hf_r_128_inner(input_ptr, output_ptr, pre_scale, post_scale, r_scale);
}

__global__ __launch_bounds__(32)
void cutlass_had_ff_r_128_kernel
(
    const float* __restrict__ input_ptr,
    float* __restrict__ output_ptr,
    const half* __restrict__ pre_scale,
    const half* __restrict__ post_scale,
    const float r_scale
)
{
    input_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    output_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    had_ff_r_128_inner(input_ptr, output_ptr, pre_scale, post_scale, r_scale);
}

__global__ __launch_bounds__(32)
void cutlass_had_hf_r_128_dual_kernel
(
    const half* __restrict__ input1_ptr,
    half* __restrict__ output1_ptr,
    const half* __restrict__ pre1_scale,
    const half* __restrict__ post1_scale,
    const half* __restrict__ input2_ptr,
    half* __restrict__ output2_ptr,
    const half* __restrict__ pre2_scale,
    const half* __restrict__ post2_scale,
    const float r_scale
)
{
    input1_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    output1_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    had_hf_r_128_inner(input1_ptr, output1_ptr, pre1_scale, post1_scale, r_scale);

    input2_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    output2_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    had_hf_r_128_inner(input2_ptr, output2_ptr, pre2_scale, post2_scale, r_scale);
}

__global__ __launch_bounds__(32)
void cutlass_had_ff_r_128_dual_kernel
(
    const float* __restrict__ input1_ptr,
    float* __restrict__ output1_ptr,
    const half* __restrict__ pre1_scale,
    const half* __restrict__ post1_scale,
    const float* __restrict__ input2_ptr,
    float* __restrict__ output2_ptr,
    const half* __restrict__ pre2_scale,
    const half* __restrict__ post2_scale,
    const float r_scale
)
{
    input1_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    output1_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    had_ff_r_128_inner(input1_ptr, output1_ptr, pre1_scale, post1_scale, r_scale);

    input2_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    output2_ptr += (size_t) gridDim.y * 128 * blockIdx.x + (size_t) blockIdx.y * 128;
    had_ff_r_128_inner(input2_ptr, output2_ptr, pre2_scale, post2_scale, r_scale);
}

/*
Compute y = (x.view(-1, 128) @ had_128).view(x.shape)
Works inplace if y == x
x and y must be same dtype, either float16 or float32
*/
void had_r_128
(
    const at::Tensor& input,
    const at::Tensor& output,
    const c10::optional<at::Tensor>& pre_scale,
    const c10::optional<at::Tensor>& post_scale,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_DIV(input, 1, 128);
    // The kernel indexes `input`/`output` as densely packed rows; a strided
    // view silently transforms the wrong elements.
    TORCH_CHECK(input.is_contiguous(), "had_r_128 requires a contiguous input");
    TORCH_CHECK(output.is_contiguous(), "had_r_128 requires a contiguous output");
    int rows = input.size(0);
    int cols = input.size(1);

    if (rows == 0)
    {
        // A zero-row batch would launch a zero-sized grid, which the CUDA/HIP
        // runtime rejects. Keep dtype validation identical for empty operands
        // and return the caller's empty output before the launch.
        if (input.dtype() == at::kHalf)
        {
            TORCH_CHECK_DTYPE(output, kHalf);
        }
        else if (input.dtype() == at::kFloat)
        {
            TORCH_CHECK_DTYPE(output, kFloat);
        }
        else
        {
            TORCH_CHECK(false, "unsupported datatype");
        }
        return;
    }

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f; // scale / sqrt(128)

    dim3 blockDim(32);
    dim3 gridDim(rows, blocks);

    if (input.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output, kHalf);
        cutlass_had_hf_r_128_kernel<<<gridDim, blockDim, 0, stream>>>
        (
            (const half*) input.data_ptr(),
            (half*) output.data_ptr(),
            (const half*) OPTPTR(pre_scale),
            (const half*) OPTPTR(post_scale),
            r_scale
        );
        cuda_check(cudaPeekAtLastError());
    }

    else if (input.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output, kFloat);
        cutlass_had_ff_r_128_kernel<<<gridDim, blockDim, 0, stream>>>
        (
            (const float*) input.data_ptr(),
            (float*) output.data_ptr(),
            (const half*) OPTPTR(pre_scale),
            (const half*) OPTPTR(post_scale),
            r_scale
        );
        cuda_check(cudaPeekAtLastError());
    }

    else TORCH_CHECK(false, "unsupported datatype");
}

void had_r_128_dual
(
    const at::Tensor& input1,
    const at::Tensor& output1,
    const c10::optional<at::Tensor>& pre_scale1,
    const c10::optional<at::Tensor>& post_scale1,
    const at::Tensor& input2,
    const at::Tensor& output2,
    const c10::optional<at::Tensor>& pre_scale2,
    const c10::optional<at::Tensor>& post_scale2,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input1.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input1, output1);
    TORCH_CHECK_SHAPES_FULL(input1, input2);
    TORCH_CHECK_SHAPES_FULL(output1, output2);
    TORCH_CHECK_DIM(input1, 2);
    TORCH_CHECK_DIV(input1, 1, 128);
    TORCH_CHECK(input1.is_contiguous(), "had_r_128_dual requires a contiguous input1");
    TORCH_CHECK(output1.is_contiguous(), "had_r_128_dual requires a contiguous output1");
    TORCH_CHECK(input2.is_contiguous(), "had_r_128_dual requires a contiguous input2");
    TORCH_CHECK(output2.is_contiguous(), "had_r_128_dual requires a contiguous output2");
    int rows = input1.size(0);
    int cols = input1.size(1);

    if (rows == 0)
    {
        // A zero-row batch would launch a zero-sized grid, which the CUDA/HIP
        // runtime rejects. Keep dtype validation identical for empty operands
        // and return the caller's empty outputs before the launch.
        if (input1.dtype() == at::kHalf)
        {
            TORCH_CHECK_DTYPE(output1, kHalf);
            TORCH_CHECK_DTYPE(output2, kHalf);
        }
        else if (input1.dtype() == at::kFloat)
        {
            TORCH_CHECK_DTYPE(output1, kFloat);
            TORCH_CHECK_DTYPE(output2, kFloat);
        }
        else
        {
            TORCH_CHECK(false, "unsupported datatype");
        }
        return;
    }

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f; // scale / sqrt(128)

    dim3 blockDim(32);
    dim3 gridDim(rows, blocks);

    if (input1.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output1, kHalf);
        cutlass_had_hf_r_128_dual_kernel<<<gridDim, blockDim, 0, stream>>>
        (
            (const half*) input1.data_ptr(),
            (half*) output1.data_ptr(),
            (const half*) OPTPTR(pre_scale1),
            (const half*) OPTPTR(post_scale1),
            (const half*) input2.data_ptr(),
            (half*) output2.data_ptr(),
            (const half*) OPTPTR(pre_scale2),
            (const half*) OPTPTR(post_scale2),
            r_scale
        );
        cuda_check(cudaPeekAtLastError());
    }

    else if (input1.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output1, kFloat);
        cutlass_had_ff_r_128_dual_kernel<<<gridDim, blockDim, 0, stream>>>
        (
            (const float*) input1.data_ptr(),
            (float*) output1.data_ptr(),
            (const half*) OPTPTR(pre_scale1),
            (const half*) OPTPTR(post_scale1),
            (const float*) input2.data_ptr(),
            (float*) output2.data_ptr(),
            (const half*) OPTPTR(pre_scale2),
            (const half*) OPTPTR(post_scale2),
            r_scale
        );
        cuda_check(cudaPeekAtLastError());
    }

    else TORCH_CHECK(false, "unsupported datatype");
}
