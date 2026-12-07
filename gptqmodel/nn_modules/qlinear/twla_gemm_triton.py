# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused ternary GEMM for TWLA inference on CUDA and ROCm.

``TwlaTorchLinear`` used to decode one input group at a time and run a
separate matmul per group. With ``group_size=128`` and ``in_features=4096``
that is 32 kernel launches, 32 unpack passes and 32 output read-modify-writes
per linear, and the decode itself expanded every word through INT64 before it
reached the matmul.

This kernel decodes the packed ternary words inside the GEMM, applies the
per-group scale and shift in the FP32 epilogue, and accumulates the whole
contraction in one launch. It reads the packed checkpoint layout directly, so
no decoded weight plane is written or retained.

Layout (same as the checkpoint): ``qweight[k // 16, n]`` holds sixteen 2-bit
codes for input channels ``k = 16 * (k // 16) + lane``; code ``trit + 1`` is
stored in bits ``2 * lane .. 2 * lane + 1``. ``scales`` and ``shifts`` are
``[num_groups, out_features]``.

For one K tile that lies inside a single group ``g`` the kernel computes::

    s = 2 ** ceil(log2(max|x[:, g]|))    # exact power of two
    product = (x[:, g] / s) @ trit(g)    # tensor-core product of exact +-1
    y += (scales[g] * product + shifts[g] * sum(x[:, g] / s)) * s

which is algebraically ``x @ (trit * scale + shift)``. Dividing the activation
by an exact power of two keeps the FP32 product bounded when an activation is
near the dtype maximum; applying the scale to ``x @ trit`` afterwards could
otherwise overflow before the scale is applied. The scale and shift stay in
FP32, and the bias is added once in the same epilogue before the single cast
to the output dtype.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

from gptqmodel.utils.arch import tuning_family
from gptqmodel.utils.triton_jit import jit as triton_jit


#: Hardware families with a measured launch. Other targets keep the portable
#: Torch path until their tile is measured.
TWLA_FUSED_FAMILIES = ("ada", "blackwell", "rdna4")

#: ``(max_small_rows, small_tile, large_tile)``; a tile is
#: ``(block_m, block_n, num_warps, num_stages)``. Measured on an Ada class
#: NVIDIA device and on RDNA4; ``blackwell`` shares the Ada tile.
_TILES = {
    "ada": (32, (16, 64, 8, 1), (64, 128, 4, 1)),
    "rdna4": (32, (16, 64, 4, 1), (64, 128, 8, 2)),
}


def twla_gemm_tile(
    rows: int, family: str, dtype: torch.dtype = torch.float16
) -> tuple[int, int, int, int]:
    """Return the launch tile for one row count, tuning family and dtype.

    FP32 operands need twice the shared memory of the half dtypes. The large
    tile does not fit the 64 KiB limit there, so FP32 keeps a bounded tile.
    """

    if dtype is torch.float32:
        return (16, 64, 4, 1) if rows <= 32 else (32, 64, 4, 1)
    max_small_rows, small, large = _TILES.get(family, _TILES["ada"])
    return small if rows <= max_small_rows else large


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


@triton_jit(do_not_specialize=["M"])
def _twla_ternary_gemm_kernel(
    x_ptr,
    qweight_ptr,
    scales_ptr,
    shifts_ptr,
    bias_ptr,
    out_ptr,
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
    stride_om,
    stride_on,
    HAS_BIAS: tl.constexpr,
    OUT_FP32: tl.constexpr,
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BLOCK_K) * BLOCK_K, BLOCK_K):
        group = k0 // group_size
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k)[None, :] * stride_xk,
            mask=(offs_m[:, None] < M) & ((k0 + offs_k)[None, :] < K),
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
        # Bound the product with an exact power-of-two row scale. The
        # activation is already FP16/BF16/FP32, and a power-of-two scale
        # preserves its significand, so this adds no rounding.
        x_abs_max = tl.max(tl.abs(x.to(tl.float32)), axis=1)
        safe = tl.maximum(x_abs_max, 1e-30)
        # Keep the power-of-two factors normal in FP32; capping the exponent
        # leaves at most a factor of four in the scaled activation.
        exponent = tl.minimum(tl.maximum(tl.ceil(tl.log2(safe)), -126.0), 126.0)
        x_inv = tl.where(x_abs_max > 0.0, tl.exp2(-exponent), 1.0)
        x_out = tl.where(x_abs_max > 0.0, tl.exp2(exponent), 1.0)
        x_scaled = (x * x_inv[:, None]).to(x.dtype)
        codes = (words[:, None, :] >> lane_bits[None, :, None]) & 3
        trits = tl.reshape(codes - 1, (BLOCK_K, BLOCK_N)).to(x.dtype)
        product = tl.dot(x_scaled, trits, input_precision="ieee")
        x_sum = tl.sum(x_scaled.to(tl.float32), axis=1)
        acc += (
            product * scale[None, :] + x_sum[:, None] * shift[None, :]
        ) * x_out[:, None]

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc += bias[None, :]

    out = acc if OUT_FP32 else acc.to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        out,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def _validate(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    shifts: torch.Tensor,
    group_size: int,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
) -> tuple[int, int, int, int]:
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
        if tensor.ndim != 2 or tuple(tensor.shape) != (groups, out_features):
            raise ValueError(
                f"TWLA GEMM `{name}` has shape {tuple(tensor.shape)}, "
                f"expected {(groups, out_features)}."
            )
        if tensor.device != x.device:
            raise ValueError(f"TWLA GEMM `{name}` must share the activation device.")
    if qweight.device != x.device:
        raise ValueError("TWLA GEMM packed weight must share the activation device.")
    if out.dtype is not x.dtype or tuple(out.shape) != (rows, out_features):
        raise ValueError(
            f"TWLA GEMM output has dtype/shape {out.dtype}/{tuple(out.shape)}, "
            f"expected {x.dtype}/{(rows, out_features)}."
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
    return rows, in_features, out_features, groups


def twla_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    shifts: torch.Tensor,
    group_size: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch the fused TWLA ternary GEMM and return the output tensor."""

    if out is None:
        out_features = qweight.shape[1]
        out = torch.empty(
            (x.shape[0], out_features), dtype=x.dtype, device=x.device
        )
    rows, in_features, out_features, _ = _validate(
        x, qweight, scales, shifts, group_size, bias, out
    )
    if rows == 0:
        return out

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
            out.stride(0),
            out.stride(1),
            HAS_BIAS=bias is not None,
            OUT_FP32=out.dtype is torch.float32,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
    return out


__all__ = [
    "TWLA_FUSED_FAMILIES",
    "twla_gemm",
    "twla_gemm_block_k",
    "twla_gemm_tile",
]
