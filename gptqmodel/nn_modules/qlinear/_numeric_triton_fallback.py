# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Triton fallback epilogue for dense linear outputs that may overflow FP32.

See ``docs/triton-dispatch.md#bf16-cancellation-overflow-repair``.
"""

import torch
import triton
import triton.language as tl

from gptqmodel.nn_modules.triton_utils.gptq_decode import neumaier_update
from gptqmodel.utils.triton_jit import jit as triton_jit
from gptqmodel.utils.triton_jit import launch_triton_cached


_BLOCK_N = 512
_NUM_WARPS = 4
_LAUNCHERS: dict[tuple, tuple] = {}


@triton_jit(do_not_specialize=["out_features", "in_features", "bias_row_stride"])
def _cast_repair_linear_output_contig_kernel(
    src_ptr,
    dst_ptr,
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_features,
    in_features,
    bias_row_stride,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Contiguous cast/repair fast path for ``[rows, out_features]`` results."""

    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < out_features
    src = tl.load(src_ptr + row * out_features + cols, col_mask, other=0.0)
    nonfinite = ~(tl.abs(src.to(tl.float32)) <= 3.4028234663852886e38) & col_mask
    out = src.to(dst_ptr.dtype.element_ty)
    if tl.max(nonfinite.to(tl.int32), axis=0) > 0:
        acc = tl.zeros((BLOCK_N,), tl.float64)
        comp = tl.zeros((BLOCK_N,), tl.float64)
        for k in tl.range(0, in_features, loop_unroll_factor=1):
            xv = tl.load(x_ptr + row * in_features + k).to(tl.float64)
            wv = tl.load(
                weight_ptr + k * out_features + cols,
                col_mask,
                other=0.0,
            ).to(tl.float64)
            acc, comp = neumaier_update(acc, comp, xv * wv)
        if HAS_BIAS:
            bv = tl.load(
                bias_ptr + row * bias_row_stride + cols,
                col_mask,
                other=0.0,
            ).to(tl.float64)
            acc, comp = neumaier_update(acc, comp, bv)
        out = tl.where(
            nonfinite,
            (acc + comp).to(dst_ptr.dtype.element_ty),
            out,
        )
    tl.store(dst_ptr + row * out_features + cols, out, col_mask)


@triton_jit(
    do_not_specialize=[
        "out_features",
        "in_features",
        "src_stride_r",
        "src_stride_c",
        "dst_stride_r",
        "dst_stride_c",
        "x_stride_r",
        "x_stride_k",
        "w_stride_k",
        "w_stride_n",
        "bias_stride_r",
        "bias_stride_n",
    ]
)
def _cast_repair_linear_output_kernel(
    src_ptr,
    dst_ptr,
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_features,
    in_features,
    src_stride_r,
    src_stride_c,
    dst_stride_r,
    dst_stride_c,
    x_stride_r,
    x_stride_k,
    w_stride_k,
    w_stride_n,
    bias_stride_r,
    bias_stride_n,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Cast ``src`` and recompute its nonfinite entries from FP64 operands.

    ``src`` is ``[rows, out_features]`` in FP32, ``x`` is ``[rows, K]``, and
    ``weight`` is ``[K, out_features]``.  Every finite entry keeps the exact
    cast of the original value; only nonfinite entries are recomputed.
    """

    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < out_features
    src = tl.load(
        src_ptr + row * src_stride_r + cols * src_stride_c,
        col_mask,
        other=0.0,
    )
    nonfinite = ~(tl.abs(src.to(tl.float32)) <= 3.4028234663852886e38) & col_mask
    out = src.to(dst_ptr.dtype.element_ty)
    if tl.max(nonfinite.to(tl.int32), axis=0) > 0:
        acc = tl.zeros((BLOCK_N,), tl.float64)
        comp = tl.zeros((BLOCK_N,), tl.float64)
        for k in tl.range(0, in_features, loop_unroll_factor=1):
            xv = tl.load(x_ptr + row * x_stride_r + k * x_stride_k).to(tl.float64)
            wv = tl.load(
                weight_ptr + k * w_stride_k + cols * w_stride_n,
                col_mask,
                other=0.0,
            ).to(tl.float64)
            acc, comp = neumaier_update(acc, comp, xv * wv)
        if HAS_BIAS:
            bv = tl.load(
                bias_ptr + row * bias_stride_r + cols * bias_stride_n,
                col_mask,
                other=0.0,
            ).to(tl.float64)
            acc, comp = neumaier_update(acc, comp, bv)
        out = tl.where(
            nonfinite,
            (acc + comp).to(dst_ptr.dtype.element_ty),
            out,
        )
    tl.store(
        dst_ptr + row * dst_stride_r + cols * dst_stride_c,
        out,
        col_mask,
    )


def _launcher_key(kernel, src, out, x, weight, bias_arg, has_bias):
    return (
        kernel,
        src.get_device(),
        src.dtype,
        out.dtype,
        x.dtype,
        weight.dtype,
        bias_arg.dtype,
        has_bias,
        src.data_ptr() & 15,
        out.data_ptr() & 15,
        x.data_ptr() & 15,
        weight.data_ptr() & 15,
        bias_arg.data_ptr() & 15 if has_bias else -1,
    )




def cast_repair_triton(src, x, weight, bias, out_dtype):
    """Cast ``src`` to ``out_dtype``, repairing nonfinite entries in FP64."""

    rows, out_features = src.shape
    if rows == 0 or out_features == 0:
        return src.to(out_dtype)

    out = torch.empty_like(src, dtype=out_dtype)
    in_features = x.shape[1]
    has_bias = bias is not None
    bias_arg = bias if has_bias else src
    device_index = src.get_device()
    grid = (rows, triton.cdiv(out_features, _BLOCK_N))

    contiguous = (
        src.is_contiguous()
        and x.is_contiguous()
        and weight.is_contiguous()
        and (
            not has_bias
            or (
                bias.is_contiguous()
                and (bias.dim() == 1 or bias.shape == src.shape)
            )
        )
    )
    if contiguous:
        bias_row_stride = 0 if (not has_bias or bias.dim() == 1) else out_features
        args = (
            src, out, x, weight, bias_arg,
            out_features, in_features, bias_row_stride,
            has_bias, _BLOCK_N,
        )
        kernel = _cast_repair_linear_output_contig_kernel
    else:
        if has_bias and bias.dim() == 1:
            bias_stride_r = 0
            bias_stride_n = bias.stride(0)
        elif has_bias:
            bias_stride_r = bias.stride(0)
            bias_stride_n = bias.stride(1)
        else:
            bias_stride_r = 0
            bias_stride_n = 0
        args = (
            src, out, x, weight, bias_arg,
            out_features, in_features,
            src.stride(0), src.stride(1),
            out.stride(0), out.stride(1),
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            bias_stride_r, bias_stride_n,
            has_bias, _BLOCK_N,
        )
        kernel = _cast_repair_linear_output_kernel

    launch_triton_cached(
        kernel,
        _LAUNCHERS,
        _launcher_key(kernel, src, out, x, weight, bias_arg, has_bias),
        grid,
        args,
        num_warps=_NUM_WARPS,
        device_index=device_index,
    )
    return out
