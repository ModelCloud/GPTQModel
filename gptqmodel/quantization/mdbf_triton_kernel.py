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

    @triton_jit(do_not_specialize=["total", "columns", "rank"])
    def _mdbf_split_or_accumulate_kernel(
        projection, signs, row_env, rank_env, max_abs, pair, output,
        projection_size, total, columns, rank, wide_programs,
        ENVELOPES: tl.constexpr, SPLIT_BLOCK: tl.constexpr,
        OUTPUTS: tl.constexpr, RANK_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        use_split = tl.load(max_abs) <= 65504.0
        start = pid * SPLIT_BLOCK
        if start < projection_size:
            offsets = start + tl.arange(0, SPLIT_BLOCK)
            mask = offsets < projection_size
            value = tl.full((SPLIT_BLOCK,), 0.0, tl.float32)
            if use_split:
                value = tl.load(projection + offsets, mask=mask, other=0.0)
            high = value.to(tl.float16)
            low = (value - high.to(tl.float32)).to(tl.float16)
            tl.store(pair + offsets, high, mask=mask)
            tl.store(pair + projection_size + offsets, low, mask=mask)

        if not use_split and pid < wide_programs:
            rank_offsets = tl.arange(0, RANK_BLOCK)
            for base in range(pid * OUTPUTS, total, wide_programs * OUTPUTS):
                offsets = base + tl.arange(0, OUTPUTS)
                rows = offsets // columns
                channels = offsets % columns
                products = tl.zeros((OUTPUTS, RANK_BLOCK), tl.float32)
                for start in range(0, rank, RANK_BLOCK):
                    indices = start + rank_offsets
                    valid = (offsets[:, None] < total) & (indices[None, :] < rank)
                    proj = tl.load(
                        projection + rows[:, None] * rank + indices[None, :],
                        mask=valid, other=0.0,
                    )
                    amplitude = tl.zeros((OUTPUTS, RANK_BLOCK), tl.float32)
                    for e in tl.static_range(ENVELOPES):
                        u_row = tl.load(row_env + channels * ENVELOPES + e).to(tl.float32)
                        u_rank = tl.load(
                            rank_env + indices * ENVELOPES + e,
                            mask=indices < rank, other=0.0,
                        ).to(tl.float32)
                        amplitude = tl.fma(u_row[:, None], u_rank[None, :], amplitude)
                    factor = channels[:, None] * rank + indices[None, :]
                    packed = tl.load(signs + (factor >> 3), mask=valid, other=0).to(tl.int32)
                    weight = tl.where(((packed >> (factor & 7)) & 1) == 0, amplitude, -amplitude)
                    products = tl.fma(proj, weight, products)
                prior = tl.load(output + offsets, mask=offsets < total, other=0.0)
                tl.store(output + offsets, prior + tl.sum(products, 1), mask=offsets < total)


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


def mdbf_triton_split_or_accumulate(
    projection: torch.Tensor,
    output: torch.Tensor,
    signs: torch.Tensor,
    row_envelopes: torch.Tensor,
    rank_envelopes: torch.Tensor,
) -> torch.Tensor:
    """Split a contiguous FP32 projection, or accumulate its wide product and emit zeros."""

    columns, rank, _ = _validate_factor(signs, row_envelopes, rank_envelopes)
    if projection.ndim != 2 or projection.shape[1] != rank or output.shape != (projection.shape[0], columns):
        raise ValueError("MDBF expected projection [M, rank] and output [M, columns].")
    if not projection.is_cuda or projection.device != signs.device or output.device != signs.device:
        raise ValueError("MDBF projection, output and factors must share a GPU.")
    if projection.dtype != torch.float32 or output.dtype != torch.float32:
        raise ValueError("MDBF projection and output must be FP32.")
    if signs.dtype != torch.uint8 or row_envelopes.dtype != torch.float16 or rank_envelopes.dtype != torch.float16:
        raise ValueError("MDBF expected uint8 signs and FP16 envelopes.")
    if not all(t.is_contiguous() for t in (projection, output, signs, row_envelopes, rank_envelopes)):
        raise ValueError("MDBF split and accumulation require contiguous tensors.")

    total = projection.numel()
    if total == 0:
        return torch.empty((2, *projection.shape), dtype=torch.float16, device=projection.device)

    max_abs = projection.abs().amax()
    pair = torch.empty((2, *projection.shape), dtype=torch.float16, device=projection.device)
    outputs = 4
    wide_programs = min(triton.cdiv(output.numel(), outputs), 128)
    programs = max(triton.cdiv(total, _DEFAULT_BLOCK), wide_programs)
    _mdbf_split_or_accumulate_kernel[(programs,)](
        projection, signs, row_envelopes, rank_envelopes, max_abs, pair, output,
        total, output.numel(), output.shape[1], projection.shape[1], wide_programs,
        ENVELOPES=row_envelopes.shape[1], SPLIT_BLOCK=_DEFAULT_BLOCK,
        OUTPUTS=outputs, RANK_BLOCK=32, num_warps=4,
    )
    return pair


__all__ = [
    "TRITON_AVAILABLE",
    "mdbf_triton_decode",
    "mdbf_triton_decode_pair",
    "mdbf_triton_split_or_accumulate",
]
