# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Two-stage grid optimization (TSGO) weight-only quantizer.

Clean-room implementation of the two-stage group-wise grid search described in
"Two-Stage Grid Optimization for Group-wise Quantization of LLMs"
(arXiv:2602.02126).  The first stage chooses a per-row, per-group affine grid
from a coarse step grid; the second stage keeps that grid fixed while running
GPTQ error feedback; the third stage refines each group's scale against the
Hessian objective, optionally including the measured input-drift matrix.

The exported tensors use the ordinary GPTQ packing contract.  No external
reference implementation was copied.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.layout import is_transformers_conv1d

from ..utils.fallback import resolve_fallback_strategy, should_use_fallback
from ..utils.logger import setup_logger
from ..utils.rocm import quant_blas_backend
from .config import FallbackStrategy, TSGOConfig
from .device_order import device_reduction_key as _device_reduction_key
from .gptq import GPTQ, conv_patch_matrix, native_correction_precision
from .quantizer import (
    SCALE_STORAGE_FLOOR,
    FitLimits,
)


log = setup_logger()

_FP16_MAX = float(torch.finfo(torch.float16).max)
_FP16_MIN_POSITIVE = float(SCALE_STORAGE_FLOOR)

# Bound the transient planes created by finiteness checks and the objective
# evaluation.  Both are reductions that do not feed codes, scales or packing.
_FINITE_CHUNK_ELEMENTS = 1 << 18
_OBJECTIVE_CHUNK_ELEMENTS = 1 << 20


@dataclass(frozen=True)
class TSGOStage1Result:
    scales: torch.Tensor
    zeros: torch.Tensor


def _all_finite(tensor: torch.Tensor) -> bool:
    """Check finiteness in bounded row chunks.

    ``torch.isfinite`` materializes a full-size boolean plane and, on some
    paths, a full-size abs plane beside it.  Reducing one bounded row slice at
    a time keeps that scratch at the chunk budget instead of the tensor size.
    """

    if tensor.numel() == 0:
        return True
    if tensor.ndim == 0:
        return bool(torch.isfinite(tensor).all())
    rows = int(tensor.shape[0])
    row_elements = tensor.numel() // max(rows, 1)
    rows_per_chunk = max(1, _FINITE_CHUNK_ELEMENTS // max(row_elements, 1))
    for start in range(0, rows, rows_per_chunk):
        if not bool(torch.isfinite(tensor[start : start + rows_per_chunk]).all()):
            return False
    return True


def _validate_finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.is_tensor(tensor):
        raise TypeError(f"TSGO: `{name}` must be a tensor.")
    if not _all_finite(tensor):
        raise ValueError(f"TSGO: `{name}` must contain only finite values.")


def _all_integral(tensor: torch.Tensor) -> bool:
    """Check that every value equals its round in bounded row chunks."""

    if tensor.numel() == 0:
        return True
    if tensor.ndim == 0:
        return bool(torch.equal(tensor, tensor.round()))
    rows = int(tensor.shape[0])
    row_elements = tensor.numel() // max(rows, 1)
    rows_per_chunk = max(1, _FINITE_CHUNK_ELEMENTS // max(row_elements, 1))
    for start in range(0, rows, rows_per_chunk):
        chunk = tensor[start : start + rows_per_chunk]
        if not torch.equal(chunk, chunk.round()):
            return False
    return True


def _validate_group_ranges(
    columns: int,
    group_ranges: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    ranges = [(int(start), int(end)) for start, end in group_ranges]
    if not ranges:
        raise ValueError("TSGO: `group_ranges` must not be empty.")
    cursor = 0
    for start, end in ranges:
        if start != cursor or end <= start:
            raise ValueError("TSGO: `group_ranges` must be contiguous, non-empty and cover every column.")
        cursor = end
    if cursor != columns:
        raise ValueError(f"TSGO: `group_ranges` covers {cursor} columns, expected {columns}.")
    return ranges


def _validate_group_map(
    group_of_column: torch.Tensor,
    columns: int,
    group_count: int,
) -> torch.Tensor:
    if not torch.is_tensor(group_of_column) or group_of_column.ndim != 1:
        raise ValueError("TSGO: `group_of_column` must be a 1-D tensor.")
    if int(group_of_column.numel()) != columns:
        raise ValueError(f"TSGO: `group_of_column` has {group_of_column.numel()} entries, expected {columns}.")
    mapping = group_of_column.to(dtype=torch.long)
    if not torch.equal(mapping, group_of_column):
        raise ValueError("TSGO: `group_of_column` must contain integer indices.")
    if mapping.numel() and (int(mapping.min().item()) < 0 or int(mapping.max().item()) >= group_count):
        raise ValueError("TSGO: `group_of_column` contains an out-of-range group index.")
    return mapping


def _scale_from_fp64(raw: torch.Tensor) -> torch.Tensor:
    """Project a candidate scale to a positive finite FP16 value."""

    clamped = raw.clamp(_FP16_MIN_POSITIVE, _FP16_MAX)
    return clamped.to(dtype=torch.float16).to(dtype=torch.float32)


def _code_bounds(
    scales: torch.Tensor,
    zeros: torch.Tensor,
    maxq: int,
    value_limit: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if value_limit is None:
        return (
            torch.zeros_like(zeros, dtype=torch.float32),
            torch.full_like(zeros, float(maxq), dtype=torch.float32),
        )
    limit = float(value_limit)
    if not math.isfinite(limit) or limit < 0.0:
        raise ValueError("TSGO: `value_limit` must be finite and non-negative.")
    steps = torch.floor(torch.full_like(scales, limit, dtype=torch.float32) / scales)
    low = torch.clamp(zeros - steps, 0.0, float(maxq))
    high = torch.clamp(zeros + steps, 0.0, float(maxq))
    return low, high


def _assign_codes(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_of_column: torch.Tensor,
    *,
    maxq: int,
    value_limit: Optional[float],
    need_recon: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Round every weight onto the already selected per-row grid."""

    low, high = _code_bounds(scales, zeros, maxq, value_limit)
    codes = torch.empty_like(weight)
    recon = torch.empty_like(weight) if need_recon else None
    for column, group in enumerate(group_of_column.tolist()):
        scale = scales[:, group]
        zero = zeros[:, group]
        lo = low[:, group]
        hi = high[:, group]
        current = weight[:, column]
        # Clamp the quotient before rounding so extreme inputs cannot overflow
        # the intermediate code, then clamp the rounded code to the finite
        # reconstruction range.
        ratio = torch.clamp(current / scale, lo - zero, hi - zero)
        code = torch.clamp(torch.round(ratio) + zero, lo, hi)
        codes[:, column] = code
        if recon is not None:
            recon[:, column] = scale * (code - zero)
    return codes, recon


def fit_stage1_grid(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    group_ranges: Sequence[Tuple[int, int]],
    *,
    bits: int,
    sym: bool,
    literal: bool,
    beta_steps: int,
    value_limit: Optional[float] = None,
) -> TSGOStage1Result:
    """Choose one scale and zero point per row/group from the beta grid.

    Candidates are ``beta = 1 - j / 100`` for ``j = 0 .. beta_steps - 1``.
    Ties keep the earliest candidate, so the result is deterministic across
    devices.  The scale is rounded to FP16 before codes and loss are scored,
    matching the checkpoint's scale storage. In literal mode, non-constant
    one-sided groups use the standard zero-anchored affine range. This lets
    the search encode negative-only groups and avoid the span-based cap for
    positive-only groups.
    """

    if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 8:
        raise ValueError("TSGO: `bits` must be an integer between 2 and 8.")
    if isinstance(beta_steps, bool) or not isinstance(beta_steps, int) or not 1 <= beta_steps <= 100:
        raise ValueError("TSGO: `beta_steps` must be an integer between 1 and 100.")
    if sym and literal:
        raise ValueError("TSGO: `literal` and `sym` are mutually exclusive.")
    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError("TSGOStage1: `weight` must be a 2-D tensor.")
    _validate_finite(weight, "weight")
    _validate_finite(hessian, "hessian")
    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError("TSGOStage1: `hessian` must be a square matrix.")
    rows, columns = weight.shape
    if hessian.shape[0] != columns:
        raise ValueError(f"TSGOStage1: `hessian` has {hessian.shape[0]} columns, expected {columns}.")
    ranges = _validate_group_ranges(columns, group_ranges)

    device = weight.device
    maxq = (1 << bits) - 1
    group_count = len(ranges)
    scales = torch.empty((rows, group_count), dtype=torch.float32, device=device)
    zeros = torch.empty_like(scales)

    for group_index, (start, end) in enumerate(ranges):
        wg = weight[:, start:end].to(dtype=torch.float32)
        hgg = hessian[start:end, start:end].to(device=device, dtype=torch.float32)
        w_min = wg.amin(dim=1).double()
        w_max = wg.amax(dim=1).double()
        zero64 = torch.zeros(rows, dtype=torch.float64, device=device)
        low = torch.minimum(w_min, zero64)
        high = torch.maximum(w_max, zero64)
        span = high - low
        zero_numerator = -low.float()
        if literal:
            one_sided = (w_min < w_max) & ((w_min >= 0.0) | (w_max <= 0.0))
            span = torch.where(one_sided, span, w_max - w_min)
            zero_numerator = torch.where(one_sided, zero_numerator, 0.0)
        elif sym:
            span = 2.0 * torch.maximum(-low, high)

        best_loss = torch.full((rows,), float("inf"), dtype=torch.float32, device=device)
        best_scale = torch.ones(rows, dtype=torch.float32, device=device)
        best_zero = torch.zeros(rows, dtype=torch.float32, device=device)

        # Two bounded group planes are reused across the beta ladder: ``work``
        # holds the candidate code then its reconstruction error, and
        # ``product`` holds the Hessian score term.
        work = torch.empty((rows, end - start), dtype=torch.float32, device=device)
        product = torch.empty_like(work)

        for step in range(beta_steps):
            beta = 1.0 - step / 100.0
            raw = torch.where(
                span == 0.0,
                torch.ones_like(span),
                beta * span / float(maxq),
            )
            scale = _scale_from_fp64(raw)

            if sym:
                zero = torch.full_like(scale, float((maxq + 1) // 2))
            else:
                zero = torch.clamp(
                    torch.round(zero_numerator / scale),
                    0.0,
                    float(maxq),
                )

            low_code, high_code = _code_bounds(
                scale.unsqueeze(1),
                zero.unsqueeze(1),
                maxq,
                value_limit,
            )
            lo = low_code[:, 0]
            hi = high_code[:, 0]
            torch.div(wg, scale.unsqueeze(1), out=work)
            work.clamp_((lo - zero).unsqueeze(1), (hi - zero).unsqueeze(1))
            work.round_()
            work.add_(zero.unsqueeze(1))
            work.clamp_(lo.unsqueeze(1), hi.unsqueeze(1))
            work.sub_(zero.unsqueeze(1))
            work.mul_(scale.unsqueeze(1))
            work.sub_(wg)
            torch.mm(work, hgg, out=product)
            product.mul_(work)
            loss = product.sum(dim=1)
            finite = torch.isfinite(loss)
            better = finite & (loss < best_loss)
            best_loss = torch.where(better, loss, best_loss)
            best_scale = torch.where(better, scale, best_scale)
            best_zero = torch.where(better, zero, best_zero)

        del work, product
        if not _all_finite(best_loss):
            raise ValueError("TSGOStage1: no finite grid candidate survived.")
        scales[:, group_index] = best_scale
        zeros[:, group_index] = best_zero

    return TSGOStage1Result(scales=scales, zeros=zeros)


def _factor_damped_hessian(
    hessian: torch.Tensor,
    damp_percent: float,
) -> Optional[torch.Tensor]:
    """Return upper ``U`` with ``U^T U = (H + lambda I)^-1`` or ``None``."""

    h = hessian.to(dtype=torch.float32)
    work = h.clone()
    diagonal = work.diagonal()
    live = diagonal != 0
    live_mean = diagonal.sum() / live.sum().clamp_min(1)
    # The placeholder regularizes the factor only. Grid scoring and scale
    # refinement use the original calibration Hessian.
    diagonal.copy_(torch.where(live, diagonal, live_mean))
    diagonal.add_(live_mean * damp_percent)
    with quant_blas_backend(h.device), native_correction_precision(h.device):
        try:
            chol, info = torch.linalg.cholesky_ex(work)
        except (RuntimeError, torch._C._LinAlgError):
            return None
        if int(info.item()) != 0 or not _all_finite(chol):
            return None
        # ``work`` is no longer needed; release it before the inverse
        # allocation so the solver workspace does not overlap a dead plane.
        del diagonal, work
        try:
            inverse = torch.cholesky_inverse(chol)
        except (RuntimeError, torch._C._LinAlgError):
            return None
        del chol
        if not _all_finite(inverse):
            return None
        try:
            lower, info = torch.linalg.cholesky_ex(inverse)
        except (RuntimeError, torch._C._LinAlgError):
            return None
        del inverse
        if int(info.item()) != 0 or not _all_finite(lower):
            return None
        upper = lower.transpose(-1, -2).contiguous()
        del lower
        return upper


def _assign_codes_gptq(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_of_column: torch.Tensor,
    *,
    bits: int,
    damp_percent: float,
    blocksize: int = 128,
    value_limit: Optional[float] = None,
    need_recon: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """Assign frozen-grid codes with GPTQ error feedback."""

    if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 8:
        raise ValueError("TSGO: `bits` must be an integer between 2 and 8.")
    if isinstance(blocksize, bool) or not isinstance(blocksize, int) or blocksize <= 0:
        raise ValueError("TSGO: `blocksize` must be a positive integer.")
    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError("TSGO: `weight` must be a 2-D tensor.")
    _validate_finite(weight, "weight")
    _validate_finite(hessian, "hessian")
    _validate_finite(scales, "scales")
    _validate_finite(zeros, "zeros")
    rows, columns = weight.shape
    if hessian.ndim != 2 or hessian.shape != (columns, columns):
        raise ValueError("TSGO: `hessian` must have shape [columns, columns].")
    if scales.ndim != 2 or scales.shape[0] != rows:
        raise ValueError("TSGO: `scales` must have shape [rows, groups].")
    if zeros.shape != scales.shape:
        raise ValueError("TSGO: `zeros` must match `scales`.")
    if bool((scales <= 0).any()) or not torch.isfinite(scales).all():
        raise ValueError("TSGO: every scale must be finite and positive.")
    if not torch.equal(zeros, zeros.round()):
        raise ValueError("TSGO: `zeros` must be integer-valued.")
    maxq = (1 << bits) - 1
    if bool((zeros < 0).any()) or bool((zeros > maxq).any()):
        raise ValueError(f"TSGO: every zero point must be in [0, {maxq}].")
    group_map = _validate_group_map(group_of_column, columns, scales.shape[1])

    w = weight.to(dtype=torch.float32)
    h = hessian.to(device=w.device, dtype=torch.float32)
    s = scales.to(device=w.device, dtype=torch.float32)
    z = zeros.to(device=w.device, dtype=torch.float32)
    diagnostics: Dict[str, Any] = {
        "status": "ok",
        "blocksize": int(blocksize),
        "damp_percent": float(damp_percent),
        "damping": 0.0,
    }
    if not bool((h != 0).any()):
        codes, recon = _assign_codes(
            w,
            s,
            z,
            group_map,
            maxq=maxq,
            value_limit=value_limit,
            need_recon=need_recon,
        )
        diagnostics["status"] = "no_feedback"
        return codes, recon, diagnostics

    diagonal = h.diagonal()
    diag_mean = float((diagonal.sum() / diagonal.count_nonzero().clamp_min(1)).item())
    diagnostics["damping"] = float(damp_percent) * diag_mean
    upper = _factor_damped_hessian(h, float(damp_percent))
    if upper is None:
        codes, recon = _assign_codes(
            w,
            s,
            z,
            group_map,
            maxq=maxq,
            value_limit=value_limit,
            need_recon=need_recon,
        )
        diagnostics["status"] = "factor_failure"
        return codes, recon, diagnostics

    low, high = _code_bounds(s, z, maxq, value_limit)
    groups = group_map.tolist()
    v = w.clone()
    recon = torch.empty_like(w) if need_recon else None
    codes = torch.empty_like(w)
    for start in range(0, columns, blocksize):
        stop = min(start + blocksize, columns)
        working = v[:, start:stop].clone()
        block_error = torch.empty_like(working)
        for local in range(stop - start):
            column = start + local
            group = groups[column]
            scale = s[:, group]
            zero = z[:, group]
            lo = low[:, group]
            hi = high[:, group]
            current = working[:, local]
            ratio = torch.clamp(current / scale, lo - zero, hi - zero)
            code = torch.clamp(torch.round(ratio) + zero, lo, hi)
            quantized = scale * (code - zero)
            codes[:, column] = code
            if recon is not None:
                recon[:, column] = quantized
            delta = (current - quantized) / upper[column, column]
            block_error[:, local] = delta
            if local + 1 < stop - start:
                working[:, local + 1 :] -= delta.unsqueeze(1) * upper[column, column + 1 : stop]
        if stop < columns:
            # ``codes`` columns after ``stop`` are not written yet, so the
            # block product is materialized directly into that tail instead
            # of allocating a full-width temporary.
            torch.mm(block_error, upper[start:stop, stop:], out=codes[:, stop:])
            v[:, stop:].sub_(codes[:, stop:])

    return codes, recon, diagnostics


def assign_codes_gptq(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_of_column: torch.Tensor,
    *,
    bits: int,
    damp_percent: float,
    blocksize: int = 128,
    value_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Assign frozen-grid codes with GPTQ error feedback."""

    return _assign_codes_gptq(
        weight,
        hessian,
        scales,
        zeros,
        group_of_column,
        bits=bits,
        damp_percent=damp_percent,
        blocksize=blocksize,
        value_limit=value_limit,
        need_recon=True,
    )


def _fp16_adjacent(scales: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the previous and next positive finite FP16 representable values."""

    half = scales.to(dtype=torch.float16).contiguous()
    bits = half.view(torch.int16).to(dtype=torch.int32) & 0x7FFF
    upper_limit = 0x7BFF

    def decode(candidate_bits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        valid = (candidate_bits >= 1) & (candidate_bits <= upper_limit)
        clamped = candidate_bits.clamp(1, upper_limit).to(dtype=torch.int16)
        values = clamped.view(torch.float16).to(dtype=torch.float32)
        return values, valid

    previous, previous_valid = decode(bits - 1)
    following, following_valid = decode(bits + 1)
    return (
        torch.where(previous_valid, previous, torch.full_like(previous, float("nan"))),
        torch.where(following_valid, following, torch.full_like(following, float("nan"))),
    )


def _objective(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    drift: Optional[torch.Tensor],
    reconstruction: torch.Tensor,
) -> float:
    rows, columns = weight.shape
    chunk_rows = max(1, _OBJECTIVE_CHUNK_ELEMENTS // max(columns, 1))
    quad = torch.zeros((), dtype=torch.float64, device=weight.device)
    linear = torch.zeros((), dtype=torch.float64, device=weight.device) if drift is not None else None
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        w_chunk = weight[start:stop]
        error = reconstruction[start:stop] - w_chunk
        grad = error @ hessian
        grad.mul_(error)
        quad.add_(grad.sum().to(dtype=torch.float64))
        if linear is not None:
            drift_grad = w_chunk @ drift
            drift_grad.mul_(error)
            linear.add_(drift_grad.sum().to(dtype=torch.float64))
    value = 0.5 * float(quad.item())
    if linear is not None:
        value += float(linear.item())
    return value


def _objective_from_residual(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    drift: Optional[torch.Tensor],
    residual: torch.Tensor,
) -> float:
    """Score ``error = -residual`` without materializing the error plane.

    The quadratic term is invariant under a sign flip and the linear drift
    term flips sign; both hold bit for bit in IEEE arithmetic, so the scalar
    matches scoring the equivalent ``reconstruction - weight`` plane.
    """

    rows, columns = weight.shape
    chunk_rows = max(1, _OBJECTIVE_CHUNK_ELEMENTS // max(columns, 1))
    quad = torch.zeros((), dtype=torch.float64, device=weight.device)
    linear = torch.zeros((), dtype=torch.float64, device=weight.device) if drift is not None else None
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        r_chunk = residual[start:stop]
        grad = r_chunk @ hessian
        grad.mul_(r_chunk)
        quad.add_(grad.sum().to(dtype=torch.float64))
        if linear is not None:
            drift_grad = weight[start:stop] @ drift
            drift_grad.mul_(r_chunk)
            linear.add_(drift_grad.sum().to(dtype=torch.float64))
    value = 0.5 * float(quad.item())
    if linear is not None:
        value -= float(linear.item())
    return value


def refine_scales(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    drift: Optional[torch.Tensor],
    scales: torch.Tensor,
    zeros: torch.Tensor,
    codes: torch.Tensor,
    group_ranges: Sequence[Tuple[int, int]],
    group_of_column: torch.Tensor,
    *,
    sweeps: int = 1,
    value_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Refine frozen-grid scales against the Hessian/drift objective.

    One sweep visits groups left to right and updates the reconstruction
    immediately.  Each continuous solution is projected onto positive finite
    FP16 values; the old value and the adjacent representable neighbours are
    scored on the same objective, and a candidate is accepted only when it
    strictly decreases that objective.
    """

    if isinstance(sweeps, bool) or not isinstance(sweeps, int) or sweeps < 1:
        raise ValueError("TSGO: `sweeps` must be a positive integer.")
    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError("TSGO: `weight` must be a 2-D tensor.")
    _validate_finite(weight, "weight")
    _validate_finite(hessian, "hessian")
    _validate_finite(scales, "scales")
    _validate_finite(zeros, "zeros")
    _validate_finite(codes, "codes")
    if drift is not None:
        _validate_finite(drift, "drift")
    rows, columns = weight.shape
    if hessian.shape != (columns, columns):
        raise ValueError("TSGO: `hessian` must have shape [columns, columns].")
    if drift is not None and drift.shape != hessian.shape:
        raise ValueError("TSGO: `drift` must match `hessian`.")
    if scales.ndim != 2 or scales.shape[0] != rows:
        raise ValueError("TSGO: `scales` must have shape [rows, groups].")
    if zeros.shape != scales.shape:
        raise ValueError("TSGO: `zeros` must match `scales`.")
    if codes.shape != weight.shape:
        raise ValueError("TSGO: `codes` must match `weight`.")
    if not _all_integral(codes):
        raise ValueError("TSGO: `codes` must be integer-valued.")
    if not _all_integral(zeros):
        raise ValueError("TSGO: `zeros` must be integer-valued.")
    if bool((scales <= 0).any()) or not torch.isfinite(scales).all():
        raise ValueError("TSGO: every scale must be finite and positive.")
    if value_limit is not None and (not math.isfinite(float(value_limit)) or float(value_limit) < 0.0):
        raise ValueError("TSGO: `value_limit` must be finite and non-negative.")

    ranges = _validate_group_ranges(columns, group_ranges)
    if len(ranges) != scales.shape[1]:
        raise ValueError("TSGO: expected one scale per group and row.")
    mapping = _validate_group_map(group_of_column, columns, len(ranges))
    expected = [group for group, (start, end) in enumerate(ranges) for _ in range(start, end)]
    if mapping.tolist() != expected:
        raise ValueError("TSGO: `group_of_column` must agree with `group_ranges`.")

    w = weight.to(dtype=torch.float32)
    h = hessian.to(device=w.device, dtype=torch.float32)
    d = None if drift is None else drift.to(device=w.device, dtype=torch.float32)
    s = scales.to(device=w.device, dtype=torch.float32).clone()
    # Widen before subtraction so unsigned codes can represent negative offsets.
    z = zeros.to(device=w.device, dtype=torch.float32)
    c = codes.to(device=w.device, dtype=torch.float32)
    residual = torch.empty_like(w)
    for group, (start, end) in enumerate(ranges):
        reconstruction = s[:, group : group + 1] * (c[:, start:end] - z[:, group : group + 1])
        residual[:, start:end] = w[:, start:end] - reconstruction

    diag = torch.diagonal(h)
    max_diag = diag.max()
    diagnostics: Dict[str, Any] = {
        "status": "ok",
        "sweeps": int(sweeps),
        "objective_before": _objective_from_residual(w, h, d, residual),
    }

    accepted = torch.zeros((), device=w.device, dtype=torch.int64)
    for _ in range(sweeps):
        for group, (start, end) in enumerate(ranges):
            u = c[:, start:end] - z[:, group : group + 1]
            h_group = h[start:end, start:end]
            d_quad = torch.sum(u * (u @ h_group), dim=1)
            b_lin = torch.sum(u * (residual @ h[:, start:end]), dim=1)
            if d is not None:
                b_lin -= torch.sum(u * (w @ d[:, start:end]), dim=1)

            threshold = 1e-12 * max_diag * torch.sum(u * u, dim=1)
            usable = torch.isfinite(d_quad) & torch.isfinite(b_lin) & (d_quad > threshold) & (d_quad > 0.0)
            old = s[:, group]
            max_code = u.abs().amax(dim=1)
            if value_limit is None:
                upper_bound = torch.full_like(old, _FP16_MAX)
            else:
                limit = float(value_limit)
                upper_bound = torch.where(
                    max_code > 0,
                    torch.full_like(old, limit) / max_code.clamp_min(1e-12),
                    torch.full_like(old, _FP16_MAX),
                ).clamp(max=_FP16_MAX)
            lower_bound = torch.full_like(old, _FP16_MIN_POSITIVE)
            continuous = old + torch.where(usable, b_lin / d_quad, torch.zeros_like(old))
            projected = torch.where(
                usable & torch.isfinite(continuous),
                _scale_from_fp64(continuous.clamp(lower_bound, upper_bound)),
                old,
            )
            previous, following = _fp16_adjacent(projected)

            best_scale = old.clone()
            best_delta_loss = torch.zeros_like(old)
            tolerance = 1e-12 * torch.maximum(torch.ones_like(d_quad), (d_quad * old * old).abs())
            candidates = (projected, previous, following)
            for candidate in candidates:
                valid = torch.isfinite(candidate) & (candidate >= lower_bound) & (candidate <= upper_bound) & usable
                delta = candidate - old
                delta_loss = 0.5 * d_quad * delta * delta - b_lin * delta
                accept = valid & (delta_loss < best_delta_loss - tolerance)
                best_scale = torch.where(accept, candidate, best_scale)
                best_delta_loss = torch.where(accept, delta_loss, best_delta_loss)

            accepted.add_((best_scale != old).sum())
            s[:, group] = best_scale
            q_slice = best_scale.unsqueeze(1) * u
            residual[:, start:end] = w[:, start:end] - q_slice

    del residual
    q = torch.empty_like(w)
    for group, (start, end) in enumerate(ranges):
        q[:, start:end] = s[:, group : group + 1] * (c[:, start:end] - z[:, group : group + 1])
    del c
    diagnostics["accepted"] = int(accepted.item())
    diagnostics["objective_after"] = _objective(w, h, d, q)
    return s, q, diagnostics


def _group_ranges(columns: int, group_size: int) -> List[Tuple[int, int]]:
    if group_size is None or group_size <= 0:
        return [(0, columns)]
    return [(start, min(start + group_size, columns)) for start in range(0, columns, group_size)]


class TSGO(GPTQ):
    """Two-stage grid optimization solver with the GPTQ packing contract."""

    def __init__(self, module: nn.Module, qcfg: Optional[TSGOConfig] = None, region_timer=None):
        super().__init__(module=module, qcfg=qcfg, region_timer=region_timer)
        if isinstance(self.module, nn.Embedding):
            raise ValueError("TSGO: embedding quantization is not supported.")

        state = getattr(module, "state", None)
        if not isinstance(state, dict):
            state = {}
        routed_expert = bool(state.get("is_routed_expert", False))
        use_drift = bool(getattr(self.qcfg, "use_drift", True))
        self._use_native_delta = use_drift and self.qcfg.stage2 and not routed_expert
        if self._use_native_delta:
            entries = state.pop("native_inp", None)
            if not entries:
                self._use_native_delta = False
                self.native_inps = []
            else:
                self.native_inps = entries
        else:
            state.pop("native_inp", None)
            self.native_inps = []

        self.R: Optional[torch.Tensor] = None
        self._tsgo_h_partials: Dict[torch.device, torch.Tensor] = {}
        self._tsgo_r_partials: Dict[torch.device, torch.Tensor] = {}
        self._tsgo_counts: Dict[torch.device, int] = {}
        self.tsgo_diagnostics: Dict[str, Any] = {}
        if not hasattr(self.quantizer, "perchannel"):
            self.quantizer.configure(perchannel=True)

    def _pad_token_features(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self._tp_pad_cols:
            return tensor
        pad = tensor.new_zeros((tensor.shape[0], self._tp_pad_cols))
        return torch.cat((tensor, pad), dim=1)

    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor],
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ):
        if row_weights is not None:
            raise ValueError("TSGO: weighted calibration rows (attention-sink weights or MoE AGQ) are not supported.")
        if isinstance(self.module, nn.Embedding):
            raise ValueError("TSGO: embedding quantization is not supported.")
        if not self._hessian_capture_enabled:
            return
        del out

        native = None
        if self._use_native_delta:
            with self.lock:
                native = self._take_native_input(batch_index)

        inp = inp.detach()
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
            if native is not None:
                native = native.unsqueeze(0)

        if isinstance(self.module, nn.Linear) or is_transformers_conv1d(self.module):
            x = inp.reshape(-1, inp.shape[-1])
            if native is not None:
                native = native.reshape(-1, native.shape[-1])
        else:
            x = conv_patch_matrix(self.module, inp)
            if native is not None:
                native = conv_patch_matrix(self.module, native)

        x = self._pad_token_features(x)
        if native is not None:
            native = self._pad_token_features(native)
            if tuple(native.shape) != tuple(x.shape):
                raise ValueError(
                    f"TSGO: native input shape {tuple(native.shape)} does not match "
                    f"quantized input shape {tuple(x.shape)} for `{self.name}`."
                )

        x = x.to(dtype=torch.float32)
        x_device = x.device
        with native_correction_precision(x_device):
            h_batch = torch.mm(x.T, x)
            if native is not None:
                f = native.to(device=x_device, dtype=torch.float32)
                r_batch = torch.mm((x - f).T, x)
                del f
            else:
                r_batch = None

        tokens = int(x.shape[0])
        if tokens == 0:
            return
        device_key = x_device
        with self.lock:
            self.fwd_counter += 1
            existing_h = self._tsgo_h_partials.get(device_key)
            if existing_h is None:
                self._tsgo_h_partials[device_key] = h_batch
            else:
                self._wait_partial_ready(device_key)
                existing_h.add_(h_batch)
            if existing_h is not None and device_key.type == "cuda":
                existing_h.record_stream(torch.cuda.current_stream(device_key))
            if r_batch is not None:
                existing_r = self._tsgo_r_partials.get(device_key)
                if existing_r is None:
                    self._tsgo_r_partials[device_key] = r_batch
                else:
                    existing_r.add_(r_batch)
                    if device_key.type == "cuda":
                        existing_r.record_stream(torch.cuda.current_stream(device_key))
            self._record_partial_ready(device_key)
            self._tsgo_counts[device_key] = self._tsgo_counts.get(device_key, 0) + tokens
            self.nsamples += tokens

    def _finalize_tsgo_moments(
        self, target_device: torch.device
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        with self.lock:
            if not self._tsgo_h_partials:
                h = None if self.H is None else self.H.to(device=target_device, dtype=torch.float32).clone()
                r = None if self.R is None else self.R.to(device=target_device, dtype=torch.float32).clone()
                return h, r

            total = sum(self._tsgo_counts.values())
            if total == 0:
                raise ValueError("TSGO: cannot quantize a module with zero calibration tokens.")
            h_total = torch.zeros((self.columns, self.columns), dtype=torch.float32, device=target_device)
            r_total = torch.zeros_like(h_total) if self._use_native_delta else None
            for device in sorted(self._tsgo_h_partials, key=_device_reduction_key):
                self._wait_partial_ready(device, on=target_device)
                h_partial = self._tsgo_h_partials[device]
                r_partial = self._tsgo_r_partials.get(device)
                h_total.add_(h_partial.to(device=target_device), alpha=2.0 / total)
                if r_partial is not None:
                    r_total.add_(r_partial.to(device=target_device), alpha=2.0 / total)
                if device == target_device and device.type == "cuda":
                    stream = torch.cuda.current_stream(device)
                    h_partial.record_stream(stream)
                    if r_partial is not None:
                        r_partial.record_stream(stream)
            self.H, self.R = h_total, r_total
            self._clear_tsgo_partials()
            return h_total, r_total

    def _grid_from_quantizer(
        self, weight: torch.Tensor, ranges: Sequence[Tuple[int, int]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        limits = FitLimits.for_module(self.module)
        scales = []
        zeros = []
        for start, end in ranges:
            self.quantizer.fit_weight(weight[:, start:end], limits)
            scales.append(self.quantizer.scale)
            zeros.append(self.quantizer.zero)
        return torch.cat(scales, dim=1), torch.cat(zeros, dim=1)

    @torch.inference_mode()
    def quantize(self, blocksize=128):
        result_device = self.module.weight.device
        # MPS lacks the FP64 scale arithmetic used by the candidate search.
        target_device = torch.device("cpu") if result_device.type == "mps" else result_device
        started = time.time()
        with native_correction_precision(target_device):
            replay, scales, zeros, g_idx, duration, loss, damp, samples = self._quantize_tsgo(
                blocksize, target_device, started
            )
        return (
            replay.to(result_device),
            scales.to(result_device),
            zeros.to(result_device),
            g_idx.to(result_device),
            duration,
            loss,
            damp,
            samples,
        )

    def _quantize_tsgo(self, blocksize, target_device, start_time):
        zero_samples = self.nsamples == 0
        h, r = self._finalize_tsgo_moments(target_device) if not zero_samples else (None, None)
        if not zero_samples and h is None:
            raise ValueError("TSGO: no Hessian is available for quantization.")
        if h is not None and not _all_finite(h):
            raise ValueError("TSGO: the accumulated Hessian contains non-finite values.")
        if r is not None and not _all_finite(r):
            raise ValueError("TSGO: the accumulated drift matrix contains non-finite values.")
        no_signal = h is None or not bool(h.diagonal().any())
        if no_signal or should_use_fallback(self.fallback, float(self.nsamples), self.expected_nsamples):
            strategy = FallbackStrategy.RTN if no_signal else resolve_fallback_strategy(self.fallback)
            result = self._fallback_quantize(
                strategy,
                blocksize,
                target_device=target_device,
                hessian_diag=None if no_signal else h.diagonal(),
            )
            self.release_hessian_state()
            self.tsgo_diagnostics = {"status": "fallback", "nsamples": self.nsamples}
            return result
        weight = self.clone_module(device=target_device)
        weight.masked_fill_(h.diagonal().eq(0).unsqueeze(0), 0.0)

        columns = self.columns
        group_size = int(self.qcfg.group_size)
        ranges = _group_ranges(columns, group_size)
        effective_group_size = group_size if group_size > 0 else columns
        group_of_column = torch.arange(columns, device=weight.device, dtype=torch.long) // effective_group_size
        value_limit = FitLimits.for_module(self.module).max_abs_value
        bits = int(self.qcfg.bits)

        if self.qcfg.stage1:
            stage1 = fit_stage1_grid(
                weight,
                h,
                ranges,
                bits=bits,
                sym=bool(self.qcfg.sym),
                literal=bool(self.qcfg.literal),
                beta_steps=int(self.qcfg.beta_steps),
                value_limit=value_limit,
            )
            scales, zeros = stage1.scales, stage1.zeros
        else:
            scales, zeros = self._grid_from_quantizer(weight, ranges)

        codes, assigned, gptq_diagnostics = _assign_codes_gptq(
            weight,
            h,
            scales,
            zeros,
            group_of_column,
            bits=bits,
            damp_percent=float(self.qcfg.damp_percent),
            blocksize=blocksize,
            value_limit=value_limit,
            need_recon=False,
        )
        del assigned

        if self.qcfg.stage2:
            scales, refined, refine_diagnostics = refine_scales(
                weight,
                h,
                r,
                scales,
                zeros,
                codes,
                ranges,
                group_of_column,
                sweeps=int(self.qcfg.sweeps),
                value_limit=value_limit,
            )
            del refined
        else:
            refine_diagnostics = {"status": "stage2_disabled"}

        drift_norm = float(torch.linalg.vector_norm(r).item()) if r is not None else 0.0
        # The drift matrix is not read again; release it before the final
        # reconstruction and loss planes are materialized.
        self.R = None
        r = None

        g_idx = torch.arange(columns, dtype=torch.int32, device=weight.device) // effective_group_size

        valid_cols = self._original_columns if self._tp_pad_cols else columns
        if self._tp_pad_cols:
            weight = weight[:, :valid_cols]
            h = h[:valid_cols, :valid_cols]
            codes = codes[:, :valid_cols]
            g_idx = g_idx[:valid_cols]
            group_count = math.ceil(valid_cols / effective_group_size)
            scales = scales[:, :group_count]
            zeros = zeros[:, :group_count]
            ranges = [(start, min(end, valid_cols)) for start, end in ranges if start < valid_cols]

        scales, zeros = self._sanitize_scale_and_log(scales, zeros)

        reconstruction = torch.empty_like(weight)
        for group, (start, end) in enumerate(ranges):
            reconstruction[:, start:end] = scales[:, group : group + 1] * (
                codes[:, start:end] - zeros[:, group : group + 1]
            )
        del codes

        error = reconstruction - weight
        del weight
        grad = error @ h
        grad.mul_(error)
        loss = 0.5 * grad.sum()
        # H already includes 2 / nsamples, so this is the mean squared
        # calibration output error per token, summed over output channels.
        avg_loss = float(loss.item())
        del grad, error
        if not math.isfinite(avg_loss):
            raise ValueError("TSGO: the reconstruction loss is non-finite.")

        self.H = None
        h = None
        replay = self.finalize_replay_pack(reconstruction).replay
        self.tsgo_diagnostics = {
            "status": "ok",
            "bits": bits,
            "group_size": group_size if group_size > 0 else valid_cols,
            "nsamples": self.nsamples,
            "avg_loss": avg_loss,
            "drift_norm": drift_norm,
            "stage1": "enabled" if self.qcfg.stage1 else "standard_grid",
            "stage2": gptq_diagnostics.get("status"),
            "refine": refine_diagnostics.get("status"),
            "refine_accepted": refine_diagnostics.get("accepted", 0),
            "objective_before": refine_diagnostics.get("objective_before"),
            "objective_after": refine_diagnostics.get("objective_after"),
        }

        self.release_hessian_state()
        duration = time.time() - start_time
        return (
            replay,
            scales,
            zeros,
            g_idx,
            duration,
            avg_loss,
            float(self.qcfg.damp_percent),
            self.nsamples,
        )

    def _clear_tsgo_partials(self) -> None:
        self._tsgo_h_partials.clear()
        self._tsgo_r_partials.clear()
        self._tsgo_counts.clear()
        self._device_hessian_partial_ready.clear()

    def release_hessian_state(self) -> None:
        self._clear_tsgo_partials()
        self.R = None
        self.native_inps = []
        super().release_hessian_state()


__all__ = [
    "TSGO",
    "TSGOStage1Result",
    "assign_codes_gptq",
    "fit_stage1_grid",
    "refine_scales",
]
