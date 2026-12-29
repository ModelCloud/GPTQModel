# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Triton factor decode for MDBF v1 checkpoints.

The packed checkpoint remains the only persistent weight representation.  Each
forward decodes the two sign-amplitude factors into temporary buffers that are
consumed immediately by the projection and then released.
"""

from __future__ import annotations

import torch

from gptqmodel.utils.triton_jit import jit as triton_jit


try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ModuleNotFoundError as exc:  # pragma: no cover - Triton is optional
    if (exc.name or "").partition(".")[0] != "triton":
        raise
    triton = None
    tl = None
    TRITON_AVAILABLE = False


_DEFAULT_BLOCK = 1024
_SUPPORTED_OUTPUT_DTYPES = (torch.float16, torch.float32)


if TRITON_AVAILABLE:

    @triton_jit(do_not_specialize=["total"])
    def _mdbf_decode_kernel(
        signs,
        row_envelopes,
        rank_envelopes,
        output,
        total,
        rank,
        ENVELOPES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total

        row = offsets // rank
        column = offsets - row * rank
        amplitude = tl.zeros((BLOCK,), tl.float32)
        for envelope in tl.static_range(0, ENVELOPES):
            row_scale = tl.load(
                row_envelopes + row * ENVELOPES + envelope,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            rank_scale = tl.load(
                rank_envelopes + column * ENVELOPES + envelope,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            amplitude += row_scale * rank_scale

        packed = tl.load(signs + (offsets >> 3), mask=mask, other=0).to(tl.int32)
        negative = (packed >> (offsets & 7)) & 1
        decoded = amplitude * (1.0 - 2.0 * negative.to(tl.float32))
        tl.store(output + offsets, decoded, mask=mask)

    @triton_jit(do_not_specialize=["total"])
    def _mdbf_decode_pair_kernel(
        signs,
        row_envelopes,
        rank_envelopes,
        output,
        total,
        rank,
        ENVELOPES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Decode one factor into FP16 high and residual components."""

        pid = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total

        row = offsets // rank
        column = offsets - row * rank
        amplitude = tl.zeros((BLOCK,), tl.float32)
        for envelope in tl.static_range(0, ENVELOPES):
            row_scale = tl.load(
                row_envelopes + row * ENVELOPES + envelope,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            rank_scale = tl.load(
                rank_envelopes + column * ENVELOPES + envelope,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            amplitude += row_scale * rank_scale

        packed = tl.load(signs + (offsets >> 3), mask=mask, other=0).to(tl.int32)
        negative = (packed >> (offsets & 7)) & 1
        decoded = amplitude * (1.0 - 2.0 * negative.to(tl.float32))
        high = decoded.to(tl.float16)
        low = (decoded - high.to(tl.float32)).to(tl.float16)
        tl.store(output + offsets, high, mask=mask)
        tl.store(output + total + offsets, low, mask=mask)

    @triton_jit(do_not_specialize=["total"])
    def _mdbf_split_fp16_kernel(
        src,
        max_abs,
        output,
        scale_out,
        total,
        LIMIT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Split FP32 values into FP16 high/low parts after range scaling."""

        pid = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total
        maximum = tl.load(max_abs)
        scale = tl.where(maximum > LIMIT, LIMIT / maximum, 1.0)
        value = tl.load(src + offsets, mask=mask, other=0.0).to(tl.float32)
        scaled = value * scale
        high = scaled.to(tl.float16)
        low = (scaled - high.to(tl.float32)).to(tl.float16)
        tl.store(output + offsets, high, mask=mask)
        tl.store(output + total + offsets, low, mask=mask)
        tl.store(scale_out, scale)


def _validate_factor(
    signs: torch.Tensor,
    row_envelopes: torch.Tensor,
    rank_envelopes: torch.Tensor,
) -> tuple[int, int, int]:
    if signs.ndim != 1 or row_envelopes.ndim != 2 or rank_envelopes.ndim != 2:
        raise ValueError("MDBF Triton decode expects 1-D signs and 2-D envelope tensors.")
    if row_envelopes.shape[1] != rank_envelopes.shape[1]:
        raise ValueError("MDBF Triton decode envelope ranks must match.")
    if row_envelopes.device != signs.device or rank_envelopes.device != signs.device:
        raise ValueError("MDBF Triton decode tensors must be on the same device.")

    rows = row_envelopes.shape[0]
    rank = rank_envelopes.shape[0]
    envelopes = row_envelopes.shape[1]
    expected_signs = (rows * rank + 7) // 8
    if signs.shape[0] != expected_signs:
        raise ValueError(
            f"MDBF Triton decode expected {expected_signs} sign bytes for "
            f"{rows}x{rank}, got {signs.shape[0]}."
        )
    return rows, rank, envelopes


def mdbf_triton_decode(
    signs: torch.Tensor,
    row_envelopes: torch.Tensor,
    rank_envelopes: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    block: int = _DEFAULT_BLOCK,
) -> torch.Tensor:
    """Decode one MDBF factor into a temporary matrix on the input device.

    ``signs`` stores the row-major sign bits for a factor with shape
    ``[rows, rank]``.  The two envelope tensors have shape
    ``[rows, envelopes]`` and ``[rank, envelopes]``.  The returned matrix is
    scratch owned by the caller and must not be retained as an inference
    cache.
    """

    if not TRITON_AVAILABLE:
        raise ImportError("MDBF Triton decode requires the `triton` package.")
    if dtype not in _SUPPORTED_OUTPUT_DTYPES:
        raise ValueError(f"MDBF Triton decode does not support output dtype {dtype}.")
    rows, rank, envelopes = _validate_factor(signs, row_envelopes, rank_envelopes)
    if rows == 0 or rank == 0:
        return torch.empty((rows, rank), dtype=dtype, device=signs.device)
    if block <= 0:
        raise ValueError("MDBF Triton decode block size must be positive.")

    output = torch.empty((rows, rank), dtype=dtype, device=signs.device)
    total = rows * rank
    _mdbf_decode_kernel[(triton.cdiv(total, block),)](
        signs,
        row_envelopes,
        rank_envelopes,
        output,
        total,
        rank,
        ENVELOPES=envelopes,
        BLOCK=block,
        num_warps=4,
    )
    return output


def mdbf_triton_decode_pair(
    signs: torch.Tensor,
    row_envelopes: torch.Tensor,
    rank_envelopes: torch.Tensor,
    *,
    block: int = _DEFAULT_BLOCK,
) -> torch.Tensor:
    """Decode one factor into FP16 high and residual components.

    The result has shape ``[2, rows, rank]``.  ``result[0] + result[1]``
    recovers roughly 22 significand bits from the FP32 amplitude, avoiding the
    cancellation failures of a single FP16 factor.
    """

    if not TRITON_AVAILABLE:
        raise ImportError("MDBF Triton decode requires the `triton` package.")
    rows, rank, envelopes = _validate_factor(signs, row_envelopes, rank_envelopes)
    if block <= 0:
        raise ValueError("MDBF Triton decode block size must be positive.")

    output = torch.empty((2, rows, rank), dtype=torch.float16, device=signs.device)
    if rows == 0 or rank == 0:
        return output
    total = rows * rank
    _mdbf_decode_pair_kernel[(triton.cdiv(total, block),)](
        signs,
        row_envelopes,
        rank_envelopes,
        output,
        total,
        rank,
        ENVELOPES=envelopes,
        BLOCK=block,
        num_warps=4,
    )
    return output


def mdbf_triton_split_fp16(
    src: torch.Tensor,
    *,
    limit: float = 32768.0,
    block: int = _DEFAULT_BLOCK,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split an FP32 tensor into FP16 high/low parts without overflow.

    Values whose magnitude exceeds ``limit`` are scaled down first.  The
    returned scalar tensor is the applied scale, so the caller can divide its
    product back in FP32.  ``high + low`` recovers the scaled FP32 value.
    """

    if not TRITON_AVAILABLE:
        raise ImportError("MDBF Triton decode requires the `triton` package.")
    if src.dtype != torch.float32:
        raise ValueError(f"MDBF Triton split expects float32, got {src.dtype}.")
    if block <= 0:
        raise ValueError("MDBF Triton split block size must be positive.")

    src = src.contiguous()
    total = src.numel()
    output = torch.empty((2, *src.shape), dtype=torch.float16, device=src.device)
    scale = torch.empty((1,), dtype=torch.float32, device=src.device)
    if total == 0:
        scale.fill_(1.0)
        return output[0], output[1], scale

    max_abs = src.abs().amax().reshape(1)
    _mdbf_split_fp16_kernel[(triton.cdiv(total, block),)](
        src,
        max_abs,
        output,
        scale,
        total,
        LIMIT=float(limit),
        BLOCK=block,
        num_warps=4,
    )
    return output[0], output[1], scale


__all__ = [
    "TRITON_AVAILABLE",
    "mdbf_triton_decode",
    "mdbf_triton_decode_pair",
    "mdbf_triton_split_fp16",
]
