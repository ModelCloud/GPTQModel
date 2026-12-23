# Copied from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/awq_triton.py

# Copyright 2024 The vLLM team.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl

from gptqmodel.utils.kernel import get_kernel_config
from gptqmodel.utils.triton_device import get_same_device_cm
from gptqmodel.utils.triton_jit import jit as triton_jit

from .scheduler import SUPPORTED_GROUP_SIZES, validate_fused_config


AWQ_TRITON_SUPPORTED_GROUP_SIZES = [-1, *SUPPORTED_GROUP_SIZES]


@triton_jit
def awq_dequantize_kernel(
    qweight_ptr,  # quantized matrix
    scales_ptr,  # scales, per group
    zeros_ptr,  # zeros, per group
    group_size,  # Should always be one of the supported group sizes
    result_ptr,  # Output matrix
    num_cols,  # input num cols in qweight
    num_rows,  # input num rows in qweight
    BLOCK_SIZE_X: tl.constexpr,
    BLOCK_SIZE_Y: tl.constexpr,
):
    # Setup the pids.
    pid_x = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)

    # Compute offsets and masks for qweight_ptr.
    offsets_y = pid_y * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)
    offsets_x = pid_x * BLOCK_SIZE_X + tl.arange(0, BLOCK_SIZE_X)
    offsets = num_cols * offsets_y[:, None] + offsets_x[None, :]

    masks_y = offsets_y < num_rows
    masks_x = offsets_x < num_cols

    masks = masks_y[:, None] & masks_x[None, :]

    # Compute offsets and masks for result output ptr.
    result_offsets_y = pid_y * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)
    result_offsets_x = pid_x * BLOCK_SIZE_X * 8 + tl.arange(0, BLOCK_SIZE_X * 8)
    result_offsets = (
        8 * num_cols * result_offsets_y[:, None] + result_offsets_x[None, :]
    )

    result_masks_y = result_offsets_y < num_rows
    result_masks_x = result_offsets_x < num_cols * 8
    result_masks = result_masks_y[:, None] & result_masks_x[None, :]

    # Load the weights.
    iweights = tl.load(qweight_ptr + offsets, masks)
    iweights = tl.interleave(iweights, iweights)
    iweights = tl.interleave(iweights, iweights)
    iweights = tl.interleave(iweights, iweights)

    # Create reverse AWQ order as tensor: [0, 4, 1, 5, 2, 6, 3, 7]
    # that will map given indices to the correct order.
    reverse_awq_order_tensor = (
        (tl.arange(0, 2) * 4)[None, :] + tl.arange(0, 4)[:, None]
    ).reshape(8)

    # Use this to compute a set of shifts that can be used to unpack and
    # reorder the values in iweights and zeros.
    shifts = reverse_awq_order_tensor * 4
    shifts = tl.broadcast_to(shifts[None, :], (BLOCK_SIZE_Y * BLOCK_SIZE_X, 8))
    shifts = tl.reshape(shifts, (BLOCK_SIZE_Y, BLOCK_SIZE_X * 8))

    # Unpack and reorder: shift out the correct 4-bit value and mask.
    iweights = (iweights >> shifts) & 0xF

    # Compute zero offsets and masks.
    zero_offsets_y = pid_y * BLOCK_SIZE_Y // group_size + tl.arange(0, 1)
    zero_offsets_x = pid_x * BLOCK_SIZE_X + tl.arange(0, BLOCK_SIZE_X)
    zero_offsets = num_cols * zero_offsets_y[:, None] + zero_offsets_x[None, :]

    zero_masks_y = zero_offsets_y < num_rows // group_size
    zero_masks_x = zero_offsets_x < num_cols
    zero_masks = zero_masks_y[:, None] & zero_masks_x[None, :]

    # Load the zeros.
    zeros = tl.load(zeros_ptr + zero_offsets, zero_masks)
    zeros = tl.interleave(zeros, zeros)
    zeros = tl.interleave(zeros, zeros)
    zeros = tl.interleave(zeros, zeros)
    zeros = tl.broadcast_to(zeros, (BLOCK_SIZE_Y, BLOCK_SIZE_X * 8))

    # Unpack and reorder: shift out the correct 4-bit value and mask.
    zeros = (zeros >> shifts) & 0xF

    # Compute scale offsets and masks.
    scale_offsets_y = pid_y * BLOCK_SIZE_Y // group_size + tl.arange(0, 1)
    scale_offsets_x = pid_x * BLOCK_SIZE_X * 8 + tl.arange(0, BLOCK_SIZE_X * 8)
    scale_offsets = num_cols * 8 * scale_offsets_y[:, None] + scale_offsets_x[None, :]
    scale_masks_y = scale_offsets_y < num_rows // group_size
    scale_masks_x = scale_offsets_x < num_cols * 8
    scale_masks = scale_masks_y[:, None] & scale_masks_x[None, :]

    # Load the scales.
    scales = tl.load(scales_ptr + scale_offsets, scale_masks)
    scales = tl.broadcast_to(scales, (BLOCK_SIZE_Y, BLOCK_SIZE_X * 8))

    # Dequantize.
    iweights = (iweights - zeros).to(tl.float32) * scales.to(tl.float32)
    iweights = iweights.to(result_ptr.type.element_ty)

    # Finally, store.
    tl.store(result_ptr + result_offsets, iweights, result_masks)


@triton_jit
def awq_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    zeros_ptr,
    scales_ptr,
    M,
    N,
    K,
    group_size,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    USE_FP32_ACCUM: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    pid_z = tl.program_id(1)

    # NOTE: This doesn't work in TRITON_INTERPRET=1 mode.  Use below instead.
    # num_pid_n = (N + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    WIDE_SCALES: tl.constexpr = scales_ptr.dtype.element_ty == tl.float32
    if WIDE_SCALES:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float64)
    elif USE_FP32_ACCUM:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=c_ptr.type.element_ty)

    # Create reverse AWQ order as tensor: [0, 4, 1, 5, 2, 6, 3, 7]
    # that will map given indices to the correct order.
    reverse_awq_order_tensor = (
        (tl.arange(0, 2) * 4)[None, :] + tl.arange(0, 4)[:, None]
    ).reshape(8)

    # Create the necessary shifts to use to unpack.
    shifts = reverse_awq_order_tensor * 4
    shifts = tl.broadcast_to(shifts[None, :], (BLOCK_SIZE_K * (BLOCK_SIZE_N // 8), 8))
    shifts = tl.reshape(shifts, (BLOCK_SIZE_K, BLOCK_SIZE_N))

    # Offsets and masks.
    offsets_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    masks_am = offsets_am < M

    offsets_bn = pid_n * (BLOCK_SIZE_N // 8) + tl.arange(0, BLOCK_SIZE_N // 8)
    masks_bn = offsets_bn < N // 8

    offsets_zn = pid_n * (BLOCK_SIZE_N // 8) + tl.arange(0, BLOCK_SIZE_N // 8)
    masks_zn = offsets_zn < N // 8

    offsets_sn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    masks_sn = offsets_sn < N

    offsets_k = pid_z * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    offsets_a = K * offsets_am[:, None] + offsets_k[None, :]
    offsets_b = (N // 8) * offsets_k[:, None] + offsets_bn[None, :]

    a_ptrs = a_ptr + offsets_a
    b_ptrs = b_ptr + offsets_b

    # NOTE: Use this in TRITON_INTERPRET=1 mode instead of tl.cdiv
    # block_offset = BLOCK_SIZE_K * SPLIT_K
    # for k in range(0, (K + block_offset - 1) // (block_offset)):
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K * SPLIT_K)):
        masks_k = offsets_k < K
        masks_a = masks_am[:, None] & masks_k[None, :]
        a = tl.load(a_ptrs, mask=masks_a, other=0.0)

        masks_b = masks_k[:, None] & masks_bn[None, :]
        b = tl.load(b_ptrs, mask=masks_b, other=0)
        b = tl.interleave(b, b)
        b = tl.interleave(b, b)
        b = tl.interleave(b, b)

        # Dequantize b.
        offsets_szk = (
            BLOCK_SIZE_K * SPLIT_K * k + pid_z * BLOCK_SIZE_K
        ) // group_size + tl.arange(0, 1)
        offsets_z = (N // 8) * offsets_szk[:, None] + offsets_zn[None, :]
        masks_zk = offsets_szk < K // group_size
        masks_z = masks_zk[:, None] & masks_zn[None, :]
        zeros_ptrs = zeros_ptr + offsets_z
        zeros = tl.load(zeros_ptrs, mask=masks_z, other=0)
        zeros = tl.interleave(zeros, zeros)
        zeros = tl.interleave(zeros, zeros)
        zeros = tl.interleave(zeros, zeros)
        zeros = tl.broadcast_to(zeros, (BLOCK_SIZE_K, BLOCK_SIZE_N))

        offsets_s = N * offsets_szk[:, None] + offsets_sn[None, :]
        masks_sk = offsets_szk < K // group_size
        masks_s = masks_sk[:, None] & masks_sn[None, :]
        scales_ptrs = scales_ptr + offsets_s
        scales = tl.load(scales_ptrs, mask=masks_s, other=0.0)
        b = ((b >> shifts) & 0xF) - ((zeros >> shifts) & 0xF)

        if WIDE_SCALES:
            # Each K tile has one scale per output column. The integer codes
            # fit in FP16, and their unscaled dot fits in FP32. Apply the
            # original FP32 scale after that dot and keep the group sum wide.
            product = tl.dot(a, b.to(a.dtype), out_dtype=tl.float32)
            accumulator += product.to(tl.float64) * scales.to(tl.float64)
        else:
            b = (b * scales).to(a.dtype)
            if USE_FP32_ACCUM:
                accumulator = tl.dot(a, b, accumulator, out_dtype=tl.float32)
            else:
                accumulator = tl.dot(a, b, accumulator, out_dtype=c_ptr.type.element_ty)

        offsets_k += BLOCK_SIZE_K * SPLIT_K
        a_ptrs += BLOCK_SIZE_K * SPLIT_K
        b_ptrs += BLOCK_SIZE_K * SPLIT_K * (N // 8)

    c = accumulator.to(c_ptr.type.element_ty)
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + N * offs_cm[:, None] + offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    if SPLIT_K == 1:
        tl.store(c_ptrs, c, mask=c_mask)
    else:
        tl.atomic_add(c_ptrs, c, mask=c_mask)


# qweights - [K     , M // 8], int32
# scales   - [K // G, M     ], float16
# zeros    - [K // G, M // 8], int32
def awq_dequantize_triton(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    block_size_x: int = 32,
    block_size_y: int = 32,
    *,
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    if qweight.ndim != 2 or scales.ndim != 2 or zeros.ndim != 2:
        raise ValueError("AWQ Triton tensors must be rank-2")
    K = qweight.shape[0]
    M = scales.shape[1]
    if K <= 0 or M <= 0 or scales.shape[0] <= 0 or K % scales.shape[0] != 0:
        raise ValueError("invalid AWQ Triton dequantization shapes")
    group_size = K // scales.shape[0]
    if (
        qweight.shape[1] != M // 8
        or scales.shape != (K // group_size, M)
        or zeros.shape != (K // group_size, M // 8)
    ):
        raise ValueError("AWQ Triton scale/zero shapes do not match packed weight")
    if M % 8:
        raise ValueError("AWQ Triton packed output features must be a multiple of 8")
    if group_size not in AWQ_TRITON_SUPPORTED_GROUP_SIZES and group_size != K:
        raise ValueError(f"unsupported AWQ Triton group_size={group_size}")
    if qweight.dtype != torch.int32 or zeros.dtype != torch.int32:
        raise ValueError("AWQ Triton dequantization requires int32 weights and zeros")
    if scales.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("AWQ Triton dequantization requires float16, bfloat16 or float32 scales")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("AWQ Triton dequantization supports float16, bfloat16 and float32 output")
    if scales.dtype != torch.float16 and output_dtype != torch.float32:
        raise ValueError(
            "AWQ Triton dequantization with non-float16 scales requires float32 output"
        )
    if qweight.device != scales.device or qweight.device != zeros.device:
        raise ValueError("AWQ Triton dequantization tensors must be on the same device")
    if not all(t.is_contiguous() for t in (qweight, zeros, scales)):
        raise ValueError("AWQ Triton dequantization tensors must be contiguous")
    # Triton's tl.arange requires power-of-two extents for both tile axes.
    for name, size in (("block_size_x", block_size_x), ("block_size_y", block_size_y)):
        if not isinstance(size, int) or size <= 0 or size & (size - 1):
            raise ValueError(f"AWQ Triton dequantization {name} ({size}) must be a positive power of two")

    # Each row tile broadcasts one group's zeros and scales. With one group
    # every tile starts in that group and the row mask covers any partial tail.
    if scales.shape[0] > 1 and group_size % block_size_y:
        raise ValueError(
            f"AWQ Triton dequantization block_size_y ({block_size_y}) must divide "
            f"group_size ({group_size}) when there are multiple groups"
        )

    # Result tensor:
    # number of rows = same as input tensor
    # number of cols = 8 x input tensor num cols
    result = torch.empty(
        qweight.shape[0],
        qweight.shape[1] * 8,
        device=qweight.device,
        dtype=output_dtype,
    )

    Y = qweight.shape[0]  # num rows
    X = qweight.shape[1]  # num cols

    def grid(META):
        return (
            triton.cdiv(X, META["BLOCK_SIZE_X"]),
            triton.cdiv(Y, META["BLOCK_SIZE_Y"]),
        )
    with get_same_device_cm(qweight):
        awq_dequantize_kernel[grid](
            qweight,
            scales,
            zeros,
            group_size,
            result,
            X,
            Y,
            BLOCK_SIZE_X=block_size_x,
            BLOCK_SIZE_Y=block_size_y,
        )

    return result


# input   - [M, K]
# qweight - [K, N // 8]
# qzeros  - [K // G, N // 8]
# scales  - [K // G, N]
# split_k_iters - parallelism along K-dimension, int, power of 2.
def awq_gemm_triton(
    input: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    split_k_iters: int,
    block_size_m: int = 32,
    block_size_n: int = 32,
    block_size_k: int = 32,
    fp32_accum: bool = None,
    output_dtype: torch.dtype | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> torch.Tensor:
    if fp32_accum is None:
        fp32_accum = get_kernel_config().fp32_accum
    if input.ndim != 2 or qweight.ndim != 2 or qzeros.ndim != 2 or scales.ndim != 2:
        raise ValueError("AWQ Triton tensors must be rank-2")
    M, K = input.shape
    if M <= 0 or K <= 0 or qweight.shape[0] != K or qweight.shape[1] <= 0:
        raise ValueError("AWQ Triton GEMM requires positive M/K and qweight.shape[0] == K")
    N = qweight.shape[1] * 8
    if N <= 0:
        raise ValueError("AWQ Triton packed N must be positive")
    if qzeros.shape[0] <= 0 or K % qzeros.shape[0] != 0:
        raise ValueError("AWQ Triton qzeros rows must be a positive divisor of K")
    group_size = K // qzeros.shape[0]
    if qzeros.shape[1] != N // 8 or scales.shape != (qzeros.shape[0], N):
        raise ValueError("AWQ Triton qzeros/scales shapes do not match packed weight")
    if input.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("AWQ Triton GEMM requires float16 or bfloat16 input")
    if scales.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            "AWQ Triton GEMM requires float16, bfloat16 or float32 scales"
        )
    if input.dtype == torch.bfloat16:
        # A BF16 dot output cannot accumulate in FP16; keep the reduction
        # wide for every BF16 caller instead of emitting an invalid tl.dot.
        fp32_accum = True
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise ValueError("AWQ Triton GEMM requires int32 packed weights and zeros")
    if any(t.device != input.device for t in (qweight, qzeros, scales)):
        raise ValueError("AWQ Triton GEMM tensors must be on the same device")
    if not all(t.is_contiguous() for t in (input, qweight, qzeros, scales)):
        raise ValueError("AWQ Triton GEMM tensors must be contiguous")
    # Validate before launching so an illegal tile cannot read the wrong
    # scale/zero group from the packed AWQ buffers.
    ok, reason = validate_fused_config(
        M=M,
        N=N,
        K=K,
        group_size=group_size,
        block_size_m=block_size_m,
        block_size_n=block_size_n,
        block_size_k=block_size_k,
        split_k_iters=split_k_iters,
        num_warps=num_warps,
        num_stages=num_stages,
        # Preserve the public low-level/legacy contract. Offline candidates
        # use the stricter default and never select a zero-work split.
        allow_empty_splits=True,
    )
    if not ok:
        raise ValueError(f"invalid AWQ Triton GEMM configuration: {reason}")

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
            split_k_iters,
        )

    if output_dtype is None:
        output_dtype = input.dtype if input.dtype == torch.bfloat16 else scales.dtype

    # A BF16 activation cannot carry the group scale in FP16, and a BF16 scale
    # must not be narrowed into the low-precision operand. Widen either case to
    # FP32 so the kernel takes its FP64-accumulated wide-scale path.
    if input.dtype == torch.bfloat16 or scales.dtype == torch.bfloat16:
        scales = scales.float().contiguous()

    if scales.dtype == torch.float32:
        accum_dtype = torch.float64
    else:
        accum_dtype = torch.float32 if fp32_accum else output_dtype
    # A single CTA owns every output element, so it can overwrite an
    # uninitialized buffer.  Atomic split-K needs a correctly initialized
    # accumulation target; do not turn this branch into ``empty``.
    result = (
        torch.empty((M, N), dtype=accum_dtype, device=input.device)
        if split_k_iters == 1
        else torch.zeros((M, N), dtype=accum_dtype, device=input.device)
    )

    # A = input, B = qweight, C = result
    # A = M x K, B = K x N, C = M x N
    launch_kwargs = {}
    if num_warps is not None:
        launch_kwargs["num_warps"] = num_warps
    if num_stages is not None:
        launch_kwargs["num_stages"] = num_stages
    with get_same_device_cm(qweight):
        awq_gemm_kernel[grid](
            input,
            qweight,
            result,
            qzeros,
            scales,
            M,
            N,
            K,
            group_size,
            BLOCK_SIZE_M=block_size_m,
            BLOCK_SIZE_N=block_size_n,
            BLOCK_SIZE_K=block_size_k,
            SPLIT_K=split_k_iters,
            USE_FP32_ACCUM=fp32_accum,
            **launch_kwargs,
        )

    if result.dtype != output_dtype:
        return result.to(output_dtype)

    return result
