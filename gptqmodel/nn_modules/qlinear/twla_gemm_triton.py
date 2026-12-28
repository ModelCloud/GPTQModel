# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused ternary GEMM for TWLA inference on CUDA and ROCm.

``TwlaTorchLinear`` used to decode one input group at a time and run a
separate matmul per group. With ``group_size=128`` and ``in_features=4096``
that is 32 kernel launches, 32 unpack passes and 32 output read-modify-writes
per linear, and the decode itself expanded every word through INT64 before it
reached the matmul.

The fused kernel reads the packed checkpoint layout directly and decodes one
K tile in registers. It applies the per-group scale and shift before the dot
product so a decoded zero cannot hide a smaller activation via cancellation.

Layout (same as the checkpoint): ``qweight[k // 16, n]`` holds sixteen 2-bit
codes for input channels ``k = 16 * (k // 16) + lane``; code ``trit + 1`` is
stored in bits ``2 * lane .. 2 * lane + 1``. ``scales`` and ``shifts`` are
``[num_groups, out_features]``.

FP16 activations use two FP16 weight terms and a wide tensor-core reduction.
BF16 likewise splits the decoded weights into BF16 terms. BF16 and FP32 use
an FP64 tile product when an FP32 tile product could overflow. The full reduction and bias addition precede the output cast.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

from gptqmodel.utils.arch import tuning_family
from gptqmodel.utils.triton_jit import jit as triton_jit


#: ``(max_small_rows, small_tile, large_tile)``; a tile is
#: ``(block_m, block_n, num_warps, num_stages)``. Measured on an Ada class
#: NVIDIA device and on RDNA4; ``blackwell`` shares the Ada tile.
_TILES = {
    "ada": (32, (16, 64, 8, 1), (64, 128, 4, 1)),
    "rdna4": (32, (16, 64, 4, 1), (64, 128, 8, 2)),
}


#: Largest column tile for the activation-narrowing kernel. Triton unrolls
#: ``tl.arange(0, BLOCK_K)``; a 65536-wide tile took minutes to compile while
#: a 4096-wide tile compiles in about a second and loops over the row.
_NARROW_BLOCK_K = 4096

#: Bound on the boolean mask scratch of the wide-column fallback. Above this
#: width the narrowing cannot run in one Triton tile, so rows are narrowed in
#: bounded chunks instead of materialising full-row isinf/zero masks at once.
_NARROW_FALLBACK_TILE_BYTES = 8 * 1024 * 1024


def twla_gemm_tile(
    rows: int, family: str, dtype: torch.dtype = torch.float16
) -> tuple[int, int, int, int]:
    """Return the launch tile for one row count, tuning family and dtype.

    The FP32 operands and the three BF16 weight components require smaller
    tiles where their shared-memory use would exceed the launch budget.
    """

    if dtype is torch.float32:
        return (16, 64, 4, 1) if rows <= 32 else (32, 64, 4, 1)
    max_small_rows, small, large = _TILES.get(family, _TILES["ada"])
    if rows <= max_small_rows:
        return small
    if dtype is torch.bfloat16 and family in ("ada", "blackwell"):
        # The three BF16 weight operands fit the NVIDIA shared-memory budget
        # with half the column tile.
        return 64, 64, 4, 1
    return large


def twla_gemm_block_k(group_size: int, in_features: int) -> int:
    """Return a K tile that never spans two quantisation groups.

    ``group_size`` is ``-1`` for the per-row form. A positive group size is a
    multiple of 16, so ``gcd(group_size, 128)`` is a multiple of 16 that
    divides the group; a smaller K tile is still a power-of-two divisor of it.
    """

    if group_size <= 0:
        block_k = 128
    else:
        block_k = math.gcd(int(group_size), 128)
    return max(16, min(block_k, triton.next_power_of_2(max(int(in_features), 16))))


@triton_jit
def _wide_tile_product(
    x_ptr,
    qweight_ptr,
    offs_m,
    offs_n,
    k0,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_qwk,
    stride_qwn,
    scale,
    shift,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Only entered when an FP32 product could overflow. Reuse the packed
    # inputs lane by lane so the wider arithmetic needs no extra workspace.
    product = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    for k in range(k0, tl.minimum(k0 + BLOCK_K, K)):
        x = tl.load(
            x_ptr + offs_m * stride_xm + k * stride_xk,
            mask=offs_m < M,
            other=0.0,
        ).to(tl.float64)
        words = tl.load(
            qweight_ptr + (k // 16) * stride_qwk + offs_n * stride_qwn,
            mask=offs_n < N,
            other=0,
        )
        trit = ((words >> (2 * (k % 16))) & 3) - 1
        weight = trit.to(tl.float32) * scale + shift
        product += x[:, None] * weight[None, :].to(tl.float64)
    return product


@triton_jit(do_not_specialize=["M"])
def _twla_ternary_gemm_kernel(
    x_ptr,
    qweight_ptr,
    scales_ptr,
    shifts_ptr,
    bias_ptr,
    out_ptr,
    wide_rows_ptr,
    M,
    N,
    K,
    group_size,
    stride_xm,
    stride_xk,
    stride_qwk,
    stride_qwn,
    stride_sg,
    stride_sn,
    stride_shg,
    stride_shn,
    stride_bias,
    stride_om,
    stride_on,
    HAS_BIAS: tl.constexpr,
    REPAIR_FP16_ROTATION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_w = tl.arange(0, BLOCK_K // 16)
    lane_bits = tl.arange(0, 16) * 2

    IS_FP16: tl.constexpr = x_ptr.dtype.element_ty == tl.float16
    ACC_DTYPE: tl.constexpr = tl.float32 if IS_FP16 or REPAIR_FP16_ROTATION else tl.float64
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_DTYPE)
    k_end = tl.cdiv(K, BLOCK_K) * BLOCK_K
    row_mask = offs_m < M
    if REPAIR_FP16_ROTATION:
        row_mask = row_mask & tl.load(wide_rows_ptr + offs_m, mask=row_mask, other=False)
        k_end = tl.where(tl.sum(row_mask.to(tl.int32), 0) > 0, k_end, 0)
    for k0 in range(0, k_end, BLOCK_K):
        group = k0 // group_size
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k)[None, :] * stride_xk,
            mask=row_mask[:, None] & ((k0 + offs_k)[None, :] < K),
            other=0.0,
        )
        words = tl.load(
            qweight_ptr
            + (k0 // 16 + offs_w)[:, None] * stride_qwk
            + offs_n[None, :] * stride_qwn,
            mask=(offs_n[None, :] < N) & ((k0 // 16 + offs_w)[:, None] < K // 16),
            other=0,
        )
        scale = tl.load(
            scales_ptr + group * stride_sg + offs_n * stride_sn,
            mask=offs_n < N,
            other=0.0,
        ).to(tl.float32)
        shift = tl.load(
            shifts_ptr + group * stride_shg + offs_n * stride_shn,
            mask=offs_n < N,
            other=0.0,
        ).to(tl.float32)
        # Finite FP16 scales and shifts give |weight| < 2**18, so this
        # bound leaves every term and the whole FP32 tile sum finite.
        if not IS_FP16 and not REPAIR_FP16_ROTATION and tl.max(tl.abs(x.to(tl.float32))) >= 2.0**110 / BLOCK_K:
            acc += _wide_tile_product(
                x_ptr, qweight_ptr, offs_m, offs_n, k0, M, N, K,
                stride_xm, stride_xk, stride_qwk, stride_qwn, scale, shift,
                BLOCK_M, BLOCK_N, BLOCK_K,
            )
        else:
            codes = (words[:, None, :] >> lane_bits[None, :, None]) & 3
            trits = tl.reshape(codes - 1, (BLOCK_K, BLOCK_N)).to(tl.float32)
            weight = trits * scale[None, :] + shift[None, :]
            if IS_FP16:
                # A sum of two FP16 checkpoint factors can round or overflow
                # in FP16. Split it into a representable leading value and
                # its residual so both tensor-core operands remain FP16.
                hi = tl.clamp(weight, -65504.0, 65504.0).to(tl.float16)
                lo = (weight - hi.to(tl.float32)).to(tl.float16)
                product = tl.dot(x, hi)
                acc += tl.dot(x, lo, product)
            elif x.dtype == tl.bfloat16:
                # Three BF16 terms retain the bits of the FP32 decoded weight.
                hi = weight.to(tl.bfloat16)
                residual = weight - hi.to(tl.float32)
                mid = residual.to(tl.bfloat16)
                lo = (residual - mid.to(tl.float32)).to(tl.bfloat16)
                product = tl.dot(x, hi)
                product = tl.dot(x, mid, product)
                acc += tl.dot(x, lo, product).to(tl.float64)
            elif REPAIR_FP16_ROTATION:
                acc += tl.dot(x, weight, input_precision="ieee")
            else:
                acc += tl.dot(x, weight, input_precision="ieee").to(tl.float64)

    if HAS_BIAS:
        bias = tl.load(
            bias_ptr + offs_n * stride_bias, mask=offs_n < N, other=0.0,
        ).to(ACC_DTYPE)
        acc += bias[None, :]

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        out,
        mask=row_mask[:, None] & (offs_n[None, :] < N),
    )


@triton_jit
def _narrow_rotated_activations_kernel(
    x_ptr,
    narrow_ptr,
    wide_rows_ptr,
    K,
    stride_xm,
    stride_xk,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    wide = 0
    for k0 in range(0, K, BLOCK_K):
        columns = k0 + tl.arange(0, BLOCK_K)
        mask = columns < K
        values = tl.load(
            x_ptr + row * stride_xm + columns * stride_xk, mask=mask, other=0.0
        )
        narrowed = values.to(tl.float16)
        tl.store(narrow_ptr + row * K + columns, narrowed, mask=mask)
        outside_range = (tl.abs(narrowed) == float("inf")) | (
            (values != 0.0) & (narrowed == 0.0)
        )
        wide += tl.sum(outside_range.to(tl.int32), 0)
    tl.store(wide_rows_ptr + row, wide > 0)


def _narrow_rotated_activations(x):
    rows, columns = x.shape
    if columns > 65536:
        narrowed = torch.empty_like(
            x, dtype=torch.float16, memory_format=torch.contiguous_format
        )
        wide_rows = torch.empty(rows, dtype=torch.bool, device=x.device)
        if rows == 0:
            return narrowed, wide_rows
        chunk_rows = max(1, _NARROW_FALLBACK_TILE_BYTES // columns)
        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            source = x[start:stop]
            narrowed_chunk = source.to(torch.float16)
            narrowed[start:stop] = narrowed_chunk
            outside_range = torch.isinf(narrowed_chunk)
            outside_range.logical_or_(
                narrowed_chunk.eq(0).logical_and_(source.ne(0))
            )
            wide_rows[start:stop] = outside_range.any(dim=1)
        return narrowed, wide_rows
    narrowed = torch.empty_like(x, dtype=torch.float16, memory_format=torch.contiguous_format)
    wide_rows = torch.empty(rows, dtype=torch.bool, device=x.device)
    with torch.cuda.device(x.device):
        _narrow_rotated_activations_kernel[(rows,)](
            x, narrowed, wide_rows, columns, *x.stride(),
            BLOCK_K=min(triton.next_power_of_2(columns), _NARROW_BLOCK_K),
        )
    return narrowed, wide_rows


def _validate(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    shifts: torch.Tensor,
    group_size: int,
    bias: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    output_dtype: torch.dtype,
) -> tuple[int, int, int]:
    if x.ndim != 2:
        raise ValueError("TWLA GEMM expects a two-dimensional activation.")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"TWLA GEMM supports FP16, BF16 and FP32 activations, got {x.dtype}.")
    if not x.is_cuda:
        raise ValueError("TWLA GEMM requires a CUDA or ROCm device.")
    rows, in_features = x.shape
    if in_features % 16:
        raise ValueError("TWLA GEMM requires in_features divisible by 16.")
    if qweight.dtype is not torch.int32 or qweight.ndim != 2:
        raise ValueError("TWLA GEMM expects an INT32 two-dimensional packed weight.")
    if qweight.shape[0] != in_features // 16:
        raise ValueError(
            f"TWLA GEMM packed weight has {qweight.shape[0]} words, expected {in_features // 16}."
        )
    out_features = qweight.shape[1]
    if group_size == 0 or group_size < -1 or (group_size > 0 and group_size % 16):
        raise ValueError("TWLA GEMM group_size must be -1 or a positive multiple of 16.")
    groups = 1 if group_size == -1 else (in_features + group_size - 1) // group_size
    for name, tensor in (("scales", scales), ("shifts", shifts)):
        if tensor.dtype != torch.float16:
            raise ValueError(f"TWLA GEMM `{name}` must use the checkpoint FP16 dtype.")
        if tensor.ndim != 2 or tuple(tensor.shape) != (groups, out_features):
            raise ValueError(
                f"TWLA GEMM `{name}` has shape {tuple(tensor.shape)}, "
                f"expected {(groups, out_features)}."
            )
        if tensor.device != x.device:
            raise ValueError(f"TWLA GEMM `{name}` must share the activation device.")
    if qweight.device != x.device:
        raise ValueError("TWLA GEMM packed weight must share the activation device.")
    if out is not None:
        if out.dtype is not output_dtype or tuple(out.shape) != (rows, out_features):
            raise ValueError(
                f"TWLA GEMM output has dtype/shape {out.dtype}/{tuple(out.shape)}, "
                f"expected {output_dtype}/{(rows, out_features)}."
            )
        if out.device != x.device:
            raise ValueError("TWLA GEMM output must share the activation device.")
    if bias is not None:
        if bias.ndim != 1 or bias.numel() != out_features:
            raise ValueError(
                f"TWLA GEMM bias has shape {tuple(bias.shape)}, expected {(out_features,)}."
            )
        if bias.device != x.device:
            raise ValueError("TWLA GEMM bias must share the activation device.")
    return rows, in_features, out_features


def twla_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    shifts: torch.Tensor,
    group_size: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    *,
    fp16_rotation: bool = False,
) -> torch.Tensor:
    """Launch the fused TWLA ternary GEMM and return the output tensor."""

    if fp16_rotation and x.dtype != torch.float32:
        raise ValueError("TWLA GEMM expects FP32 values for a widened FP16 rotation.")
    output_dtype = torch.float16 if fp16_rotation else x.dtype
    rows, in_features, out_features = _validate(x, qweight, scales, shifts, group_size, bias, out, output_dtype)
    if out is None:
        out = torch.empty((rows, out_features), dtype=output_dtype, device=x.device)
    if rows == 0 or out_features == 0:
        return out

    if fp16_rotation:
        # Keep the FP16 tensor-core path for ordinary rows. The second launch
        # skips their work on device and overwrites rows whose rotated values
        # overflow or round to zero in half precision.
        narrowed, wide_rows = _narrow_rotated_activations(x)
        _launch_twla_gemm(narrowed, qweight, scales, shifts, group_size, bias, out)
        _launch_twla_gemm(x, qweight, scales, shifts, group_size, bias, out, wide_rows=wide_rows)
    else:
        _launch_twla_gemm(x, qweight, scales, shifts, group_size, bias, out)
    return out


def _launch_twla_gemm(x, qweight, scales, shifts, group_size, bias, out, *, wide_rows=None):
    rows, in_features = x.shape
    out_features = qweight.shape[1]
    block_m, block_n, num_warps, num_stages = twla_gemm_tile(
        rows, tuning_family(x.device), x.dtype
    )
    block_k = twla_gemm_block_k(group_size, in_features)
    effective_group = in_features if group_size == -1 else int(group_size)
    grid = (
        triton.cdiv(rows, block_m),
        triton.cdiv(out_features, block_n),
    )
    with torch.cuda.device(x.device):
        _twla_ternary_gemm_kernel[grid](
            x,
            qweight,
            scales,
            shifts,
            bias if bias is not None else qweight,
            out,
            wide_rows if wide_rows is not None else qweight,
            rows,
            out_features,
            in_features,
            effective_group,
            x.stride(0),
            x.stride(1),
            qweight.stride(0),
            qweight.stride(1),
            scales.stride(0),
            scales.stride(1),
            shifts.stride(0),
            shifts.stride(1),
            bias.stride(0) if bias is not None else 0,
            out.stride(0),
            out.stride(1),
            HAS_BIAS=bias is not None,
            REPAIR_FP16_ROTATION=wide_rows is not None,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )


__all__ = [
    "twla_gemm",
    "twla_gemm_block_k",
    "twla_gemm_tile",
]
