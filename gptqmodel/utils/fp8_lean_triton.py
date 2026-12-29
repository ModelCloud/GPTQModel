# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Triton range guards for the BF16 FP8 lean W8A16 path.

The lean row/tensor epilogue computes ``x @ codes.T`` in FP32 and applies the
weight scale to the result. A BF16 activation row can make that unscaled
reduction overflow FP32 before the scale brings it back into range. Splitting
every row into large and small operands prevents the overflow but doubles the
GEMM row count for ordinary inputs.

The prescale kernel shifts high-magnitude rows before one GEMM. The epilogue
restores their magnitude in FP64 before applying scale and bias. It sums small
terms separately when a shift could discard them, recomputes nonfinite dots
from the original operands, and widens scale arithmetic near bias cancellation.
"""

from __future__ import annotations

from typing import Optional

import torch

from .fp8_block_triton import (
    TRITON_AVAILABLE,
    _direct_launch_ready,
    _launch_device,
    _triton_driver,
)
from .triton_jit import jit as triton_jit


if TRITON_AVAILABLE:
    import triton.language as tl

    @triton_jit
    def _prescale_bf16_rows(
        x_ptr,
        scaled_ptr,
        restore_ptr,
        features,
        stride_m,
        stride_k,
        SAFE_MAX: tl.constexpr,
        RESTORE: tl.constexpr,
        SMALL_LIMIT: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        k = tl.arange(0, BLOCK_K)
        mask = k < features
        x = tl.load(x_ptr + row * stride_m + k * stride_k, mask=mask, other=0).to(tl.float32)
        magnitude = tl.abs(x)
        largest = tl.max(magnitude, 0)
        # Reduce the small-term predicate to one scalar before the shift is
        # known, then recompute ``small`` from ``x`` below.  Keeping only the
        # single ``x`` vector live across the reductions halves the register
        # footprint, so a wide row no longer spills to device-local memory.
        small_any = tl.max(
            ((magnitude > 0.0) & (magnitude < SMALL_LIMIT)).to(tl.int32), 0
        )
        prescale = (largest > SAFE_MAX) & (largest < float("inf"))
        # A negative restore value marks rows whose small terms are withheld
        # from the GEMM and reduced separately in the epilogue.
        mixed = prescale & (small_any != 0)
        restore = tl.where(prescale, tl.where(mixed, -RESTORE, RESTORE), 1.0)
        magnitude = tl.abs(x)
        small = (magnitude > 0.0) & (magnitude < SMALL_LIMIT)
        scaled = tl.where(prescale & small, 0.0, x) * tl.where(prescale, 1.0 / RESTORE, 1.0)
        tl.store(scaled_ptr + row * features + k, scaled.to(tl.bfloat16), mask)
        tl.store(restore_ptr + row, restore)

    @triton_jit
    def _fp8_lean_epilogue_kernel(
        out_ptr,
        product_ptr,
        x_ptr,
        codes_ptr,
        scale_ptr,
        bias_ptr,
        restore_ptr,
        rows,
        out_features,
        in_features,
        out_sr,
        out_sc,
        product_sr,
        product_sc,
        x_sr,
        x_sc,
        codes_sr,
        codes_sc,
        scale_stride,
        bias_stride,
        HAS_BIAS: tl.constexpr,
        INVERSE: tl.constexpr,
        MIN_ACTIVATION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < rows
        n_mask = offs_n < out_features
        mask = m_mask[:, None] & n_mask[None, :]

        product = tl.load(
            product_ptr + offs_m[:, None] * product_sr + offs_n[None, :] * product_sc,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        scale = tl.load(
            scale_ptr + offs_n * scale_stride,
            mask=n_mask,
            other=1.0,
        ).to(tl.float32)
        if INVERSE:
            value = product / scale[None, :]
        else:
            value = product * scale[None, :]
        if HAS_BIAS:
            bias = tl.load(
                bias_ptr + offs_n * bias_stride,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            value = value + bias[None, :]

        restore = tl.load(restore_ptr + offs_m, mask=m_mask, other=1.0)
        ordinary = restore[:, None] == 1.0
        mixed = restore < 0.0
        # An ordered comparison is false for both infinities and NaNs.
        recompute = mask & (
            ~(tl.abs(product) < float("inf"))
            | (ordinary & ~(tl.abs(value) < float("inf")))
        )
        needs_dot = recompute | (mask & mixed[:, None])
        repair = mask & (~ordinary | recompute)
        if HAS_BIAS:
            # Losing 12 bits to cancellation can expose the preceding FP32
            # scale rounding. Widen the scale and bias arithmetic on those lanes.
            cancellation = mask & (tl.abs(value) < tl.abs(bias[None, :]) * (2.0**-12))
            repair |= cancellation
        needs_repair = tl.max(tl.max(repair.to(tl.int32), axis=1), axis=0) != 0
        if needs_repair:
            wide = product.to(tl.float64) * tl.abs(restore[:, None]).to(tl.float64)
            if tl.max(tl.max(needs_dot.to(tl.int32), axis=1), axis=0) != 0:
                dot = tl.zeros((BLOCK_M, BLOCK_N), tl.float64)
                small_limit = tl.abs(restore) * MIN_ACTIVATION
                for k in range(in_features):
                    x = tl.load(
                        x_ptr + offs_m * x_sr + k * x_sc,
                        mask=m_mask,
                        other=0.0,
                    ).to(tl.float32)
                    code = tl.load(
                        codes_ptr + offs_n * codes_sr + k * codes_sc,
                        mask=n_mask,
                        other=0.0,
                    ).to(tl.float64)
                    # Keep the tiny terms away from the large partial product
                    # until its reduction completes, including cancellation.
                    small = tl.abs(x) < small_limit
                    operands = tl.where(
                        recompute | (mixed[:, None] & small[:, None]), x[:, None], 0.0
                    )
                    dot += operands.to(tl.float64) * code[None, :]
                wide = tl.where(recompute, dot, wide + dot)
            scale64 = scale.to(tl.float64)
            if INVERSE:
                wide = wide / scale64[None, :]
            else:
                wide = wide * scale64[None, :]
            if HAS_BIAS:
                wide = wide + bias.to(tl.float64)[None, :]
            corrected = wide.to(out_ptr.dtype.element_ty)
            result = tl.where(repair, corrected, value.to(out_ptr.dtype.element_ty))
        else:
            result = value.to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_m[:, None] * out_sr + offs_n[None, :] * out_sc,
            result,
            mask=mask,
        )


def fp8_lean_epilogue_supported(device: torch.device, in_features: int) -> bool:
    """Whether the BF16 lean epilogue/repair kernel may launch on *device*."""

    return TRITON_AVAILABLE and device.type == "cuda" and 0 < in_features <= 32768


def _next_power_of_two(value: int) -> int:
    return 1 if value <= 1 else 1 << (value - 1).bit_length()


_LEAN_LAUNCHERS: dict[tuple, tuple] = {}
_LEAN_LAUNCHERS_MAX = 64


def fp8_lean_prescale(
    x: torch.Tensor, *, safe_exponent: int, min_activation: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one BF16 GEMM operand and a per-row power-of-two restore factor."""

    rows, features = x.shape
    scaled = torch.empty((rows, features), dtype=x.dtype, device=x.device)
    restore = torch.empty(rows, dtype=torch.float32, device=x.device)
    factor = 2.0 ** (128 - safe_exponent)
    block_k = _next_power_of_two(features)
    # A single row is one Triton program.  A wide block (up to the 32768
    # element lean width) needs more warps so each thread holds fewer
    # elements; four warps spilled 160 registers per thread at 32768.
    num_warps = 4 if block_k <= 4096 else 8
    with _launch_device(x.device):
        _prescale_bf16_rows[(rows,)](
            x,
            scaled,
            restore,
            features,
            *x.stride(),
            SAFE_MAX=2.0**safe_exponent,
            RESTORE=factor,
            SMALL_LIMIT=min_activation * factor,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    return scaled, restore


def fp8_lean_epilogue(
    product: torch.Tensor,
    x: torch.Tensor,
    codes: torch.Tensor,
    scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    restore: torch.Tensor,
    *,
    inverse: bool,
    min_activation: float,
) -> torch.Tensor:
    """Apply the lean scale/bias epilogue, repairing exceptional values in FP64.

    ``product`` is the FP32 GEMM result using the prescaled activation rows.
    Restore the row magnitude in FP64 before scaling any shifted row or
    adding its bias. Sum the withheld terms of mixed-range rows separately
    and recompute nonfinite elements from the original operands. ``scale``
    and ``bias`` must be FP32 on ``x.device``.
    """

    rows, in_features = x.shape
    if not fp8_lean_epilogue_supported(x.device, in_features):
        raise RuntimeError("Unsupported device or input width for the FP8 lean Triton epilogue.")
    out_features = codes.shape[0]
    if product.shape != (rows, out_features):
        raise ValueError("The FP8 lean product must match (rows, out_features).")
    if x.dtype != torch.bfloat16 or codes.dtype != torch.bfloat16:
        raise ValueError("The FP8 lean epilogue expects BF16 activation and code operands.")
    if product.dtype != torch.float32 or product.device != x.device:
        raise ValueError("The FP8 lean product must be FP32 on the activation device.")
    if codes.device != x.device or scale.device != x.device:
        raise ValueError("The FP8 lean epilogue operands must share the activation device.")
    if scale.dtype != torch.float32:
        raise ValueError("The FP8 lean scale must be FP32.")
    if bias is not None and (bias.device != x.device or bias.dtype != torch.float32):
        raise ValueError("The FP8 lean bias must be FP32 on the activation device.")
    if (
        restore.shape != (rows,)
        or restore.dtype != torch.float32
        or restore.device != x.device
        or not restore.is_contiguous()
    ):
        raise ValueError("The FP8 lean row restore factors must be contiguous FP32 on the activation device.")
    if codes.shape != (out_features, in_features):
        raise ValueError("The FP8 lean codes must match (out_features, in_features).")
    if scale.dim() > 1 or (
        scale.dim() == 1 and scale.shape[0] not in (1, out_features)
    ):
        raise ValueError("The FP8 lean scale must be scalar or per output feature.")
    if bias is not None and (
        bias.dim() > 1 or (bias.dim() == 1 and bias.shape[0] not in (1, out_features))
    ):
        raise ValueError("The FP8 lean bias must be scalar or per output feature.")

    has_bias = bias is not None
    bias_arg = bias if has_bias else scale
    # A one-element view broadcasts like a scalar even if its stride is nonzero.
    scale_stride = scale.stride(0) if scale.dim() == 1 and scale.shape[0] != 1 else 0
    bias_stride = bias.stride(0) if has_bias and bias.dim() == 1 and bias.shape[0] != 1 else 0

    out = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
    if rows == 0 or out_features == 0:
        return out

    block_n = min(64, _next_power_of_two(out_features))
    block_m = 1 if rows <= 8 else 16
    grid = (
        (rows + block_m - 1) // block_m,
        (out_features + block_n - 1) // block_n,
    )
    num_warps = 4 if block_m * block_n >= 512 else 2
    args = (
        out,
        product,
        x,
        codes,
        scale,
        bias_arg,
        restore,
        rows,
        out_features,
        in_features,
        out.stride(0),
        out.stride(1),
        product.stride(0),
        product.stride(1),
        x.stride(0),
        x.stride(1),
        codes.stride(0),
        codes.stride(1),
        scale_stride,
        bias_stride,
        has_bias,
        inverse,
        min_activation,
        block_m,
        block_n,
    )
    # ``JITFunction.run`` re-binds and re-specializes every runtime argument and
    # rebuilds the cache key on each call. The lean epilogue runs once per
    # BF16 linear, so keep the compiled launcher and pass the same tuple
    # directly; the stream is still read per call, preserving graph capture.
    key = (
        x.device.index,
        x.dtype,
        codes.dtype,
        product.dtype,
        scale.dtype,
        bias.dtype if has_bias else None,
        # Triton specializes each pointer on 16-byte divisibility.
        out.data_ptr() & 15,
        product.data_ptr() & 15,
        x.data_ptr() & 15,
        codes.data_ptr() & 15,
        scale.data_ptr() & 15,
        bias_arg.data_ptr() & 15 if has_bias else -1,
        restore.data_ptr() & 15,
        rows,
        out_features,
        in_features,
        out.stride(0),
        out.stride(1),
        product.stride(0),
        product.stride(1),
        x.stride(0),
        x.stride(1),
        codes.stride(0),
        codes.stride(1),
        scale_stride,
        bias_stride,
        has_bias,
        inverse,
        min_activation,
        block_m,
        block_n,
        num_warps,
    )
    entry = _LEAN_LAUNCHERS.get(key)
    if entry is not None and _direct_launch_ready():
        run, function, packed_metadata, grid_0, grid_1, device_index = entry
        with _launch_device(x.device):
            stream = _triton_driver.active.get_current_stream(device_index)
            run(
                grid_0,
                grid_1,
                1,
                stream,
                function,
                packed_metadata,
                None,
                None,
                None,
                *args,
            )
        return out

    with _launch_device(x.device):
        kernel = _fp8_lean_epilogue_kernel[grid](
            *args[:20],
            HAS_BIAS=has_bias,
            INVERSE=inverse,
            MIN_ACTIVATION=min_activation,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    if _direct_launch_ready() and len(_LEAN_LAUNCHERS) < _LEAN_LAUNCHERS_MAX:
        try:
            run = kernel.run
            _LEAN_LAUNCHERS[key] = (
                run,
                kernel.function,
                kernel.packed_metadata,
                grid[0],
                grid[1],
                x.device.index,
            )
        except Exception:
            pass
    return out


__all__ = [
    "fp8_lean_epilogue",
    "fp8_lean_epilogue_supported",
    "fp8_lean_prescale",
]
