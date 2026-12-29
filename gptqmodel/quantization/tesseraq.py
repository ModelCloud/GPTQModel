# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Clean-room TesseraQ quantization math (arXiv:2410.19103v1).

TesseraQ reconstructs a decoder block by learning per-weight rounding
variables and per-group dequantization scale factors. This module owns only
the calibration-time math: group grid construction, progressive adaptive
rounding primitives, scale folding and the final integer-code export. Model
replay and checkpoint packing live in their respective processors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import torch


_ACTIVATIONS = ("rectified", "sigmoid")
_DIRECTIONS = ("high_score", "low_score")
_INT32_MAX = 2**31 - 1
_CHUNK_ELEMENTS = 4_000_000
_ONESHOT_CHUNK_ELEMENTS = 1_000_000
_FINITE_CHECK_ELEMENTS = 500_000


@dataclass
class TesseraQGrid:
    """Per-group asymmetric affine grid for one ``[out, in]`` weight."""

    scale: torch.Tensor
    zero: torch.Tensor
    maxq: int
    g_idx: torch.Tensor


@dataclass
class TesseraQState:
    """Differentiable rounding state for one weight matrix."""

    nu: torch.Tensor
    v: torch.Tensor
    hard_mask: torch.Tensor
    hard_code: torch.Tensor


@dataclass
class TesseraQResult:
    """Hardened integer codes and folded per-group parameters.

    ``dequantized`` is a transient calibration value and may be discarded
    after the caller consumes it; inference uses ``codes``, ``scales``,
    ``zeros`` and ``g_idx`` directly.

    The block processor populates ``loss_before`` and ``loss_after`` with the
    mean per-token squared output error over the full calibration capture.
    It evaluates initial soft weights and finalized hard weights against
    the same clean targets and excludes masked padding.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    g_idx: torch.Tensor
    dequantized: torch.Tensor
    loss_before: float = 0.0
    loss_after: float = 0.0


def _validate_activation(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"TesseraQ: activation must be a string, got {type(name).__name__}.")
    normalized = name.strip().lower()
    if normalized not in _ACTIVATIONS:
        raise ValueError(f"TesseraQ: activation must be one of {_ACTIVATIONS}, got {name!r}.")
    return normalized


def _work_dtype(value: torch.Tensor) -> torch.dtype:
    """Use FP64 for FP64 inputs and FP32 for every narrower floating input."""
    return torch.float64 if value.dtype == torch.float64 else torch.float32


def _all_finite_chunked(tensor: torch.Tensor, budget: int = _FINITE_CHECK_ELEMENTS) -> bool:
    """Check finiteness without materializing a full-tensor boolean mask."""
    if tensor.numel() == 0:
        return True
    if tensor.numel() <= budget:
        return bool(torch.isfinite(tensor).all())
    ok = None
    if tensor.is_contiguous():
        flat = tensor.reshape(-1)
        for start in range(0, flat.numel(), budget):
            part = torch.isfinite(flat[start : start + budget]).all()
            ok = part if ok is None else ok & part
    else:
        rows = tensor.shape[0]
        row_numel = tensor.numel() // rows
        step = max(1, budget // max(1, row_numel))
        for start in range(0, rows, step):
            part = torch.isfinite(tensor[start : start + step]).all()
            ok = part if ok is None else ok & part
    return bool(ok)


def _validate_weight(weight: torch.Tensor, *, name: str = "weight") -> None:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"TesseraQ: {name} must be a torch.Tensor.")
    if weight.ndim != 2:
        raise ValueError(f"TesseraQ: {name} must be 2-D [out, in], got shape {tuple(weight.shape)}.")
    if weight.numel() == 0:
        raise ValueError(f"TesseraQ: {name} must be nonempty, got shape {tuple(weight.shape)}.")
    if not weight.is_floating_point():
        raise ValueError(f"TesseraQ: {name} must be floating point, got {weight.dtype}.")
    if not _all_finite_chunked(weight):
        raise ValueError(f"TesseraQ: {name} must contain only finite values.")


def _validate_grid(
    grid: TesseraQGrid,
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(grid, TesseraQGrid):
        raise TypeError(f"TesseraQ: grid must be TesseraQGrid, got {type(grid).__name__}.")
    if isinstance(grid.maxq, bool) or not isinstance(grid.maxq, int) or grid.maxq < 1:
        raise ValueError(f"TesseraQ: grid maxq must be a positive integer, got {grid.maxq!r}.")
    if grid.maxq > _INT32_MAX:
        raise ValueError(f"TesseraQ: grid maxq must fit in int32, got {grid.maxq}.")
    for name, tensor in (
        ("scale", grid.scale),
        ("zero", grid.zero),
        ("g_idx", grid.g_idx),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"TesseraQ: grid.{name} must be a torch.Tensor.")

    rows, columns = weight.shape
    if grid.scale.ndim != 2 or grid.scale.shape[0] != rows:
        raise ValueError(
            "TesseraQ: grid scale must be [out, groups] matching the weight rows, "
            f"got {tuple(grid.scale.shape)} for weight {tuple(weight.shape)}."
        )
    groups = grid.scale.shape[1]
    if groups < 1:
        raise ValueError("TesseraQ: grid must contain at least one group.")
    if grid.zero.shape != grid.scale.shape:
        raise ValueError(
            "TesseraQ: grid zero must share the scale shape, "
            f"got {tuple(grid.zero.shape)} vs {tuple(grid.scale.shape)}."
        )
    if grid.g_idx.ndim != 1 or grid.g_idx.numel() != columns:
        raise ValueError(f"TesseraQ: grid g_idx must have length {columns}, got {tuple(grid.g_idx.shape)}.")
    if not grid.scale.is_floating_point() or not grid.zero.is_floating_point():
        raise ValueError("TesseraQ: grid scale and zero must be floating point.")
    if grid.g_idx.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("TesseraQ: grid g_idx must be an integer tensor.")
    if grid.scale.device != weight.device or grid.zero.device != weight.device or grid.g_idx.device != weight.device:
        raise ValueError("TesseraQ: grid tensors must live on the weight device.")
    if not bool(torch.isfinite(grid.scale).all()) or not bool((grid.scale > 0).all()):
        raise ValueError("TesseraQ: grid scales must be finite and strictly positive.")
    if not bool(torch.isfinite(grid.zero).all()):
        raise ValueError("TesseraQ: grid zero points must be finite.")
    if bool(((grid.zero < 0) | (grid.zero > grid.maxq)).any()):
        raise ValueError(f"TesseraQ: grid zero points must lie in [0, {grid.maxq}].")
    if bool((grid.zero != torch.round(grid.zero)).any()):
        raise ValueError("TesseraQ: grid zero points must be integral.")
    g_idx = grid.g_idx.to(torch.int64)
    if bool((g_idx < 0).any()) or bool((g_idx >= groups).any()):
        raise ValueError("TesseraQ: grid g_idx entries must lie in [0, groups).")
    return grid.scale, grid.zero


def _expand_grid(
    grid: TesseraQGrid,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    g_idx = grid.g_idx.to(torch.int64)
    scale = grid.scale.index_select(1, g_idx).to(dtype=dtype)
    zero = grid.zero.index_select(1, g_idx).to(dtype=dtype)
    return scale, zero


def _contiguous_group_layout(
    grid: TesseraQGrid,
    columns: int,
) -> Optional[Tuple[int, int, int]]:
    """Return ``(group_size, full_groups, tail)`` for contiguous equal groups.

    ``build_grid`` assigns every column to ``column // group_size``.  When
    ``g_idx`` has that shape, per-group metadata can be broadcast over a view
    instead of expanding a full ``[rows, columns]`` scale/zero plane.  The
    check runs on a small host copy of ``g_idx``; arbitrary ``g_idx`` layouts
    return ``None`` and keep the general index-select path.
    """
    if columns <= 0:
        return None
    groups = grid.scale.shape[1]
    if groups < 1 or grid.g_idx.numel() != columns:
        return None
    g_idx = grid.g_idx.detach().to(device="cpu", dtype=torch.int64)
    if groups == 1:
        if bool((g_idx != 0).any()):
            return None
        return columns, 1, 0
    if int(g_idx[0]) != 0 or int(g_idx[-1]) != groups - 1:
        return None
    diffs = g_idx[1:] - g_idx[:-1]
    if bool(((diffs != 0) & (diffs != 1)).any()):
        return None
    if int((diffs == 1).sum()) != groups - 1:
        return None
    first_change = int(torch.nonzero(diffs == 1, as_tuple=False)[0].item()) + 1
    if first_change <= 0:
        return None
    full_groups = columns // first_change
    tail = columns - full_groups * first_change
    if full_groups + (1 if tail else 0) != groups:
        return None
    expected = torch.arange(columns, dtype=torch.int64) // first_change
    if not torch.equal(g_idx, expected):
        return None
    return first_change, full_groups, tail


def _iter_group_chunks(
    layout: Tuple[int, int, int],
    rows: int,
    columns: int,
    budget: Optional[int] = None,
):
    """Yield bounded column slices covering contiguous group layout."""
    if budget is None:
        budget = _CHUNK_ELEMENTS
    group_size, full_groups, tail = layout
    if full_groups:
        max_groups = max(1, budget // max(1, rows * group_size))
        chunk_count = (full_groups + max_groups - 1) // max_groups
        chunk_groups = (full_groups + chunk_count - 1) // chunk_count
        for g0 in range(0, full_groups, chunk_groups):
            g1 = min(full_groups, g0 + chunk_groups)
            yield False, g0, g1, g0 * group_size, g1 * group_size
    if tail:
        start = full_groups * group_size
        yield True, full_groups, full_groups + 1, start, columns


def _strided_group_view(
    tensor: torch.Tensor,
    rows: int,
    columns: int,
    full_groups: int,
    group_size: int,
) -> torch.Tensor:
    """View contiguous ``[rows, columns]`` as ``[rows, full_groups, group_size]``."""
    return tensor.as_strided(
        (rows, full_groups, group_size),
        (columns, group_size, 1),
    )


def _validate_state_structure(state: TesseraQState) -> None:
    if not isinstance(state, TesseraQState):
        raise TypeError(f"TesseraQ: state must be TesseraQState, got {type(state).__name__}.")
    for name, tensor in (
        ("nu", state.nu),
        ("v", state.v),
        ("hard_mask", state.hard_mask),
        ("hard_code", state.hard_code),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"TesseraQ: state.{name} must be a torch.Tensor.")
    if state.nu.ndim != 2 or state.v.ndim != 2:
        raise ValueError("TesseraQ: state nu and v must be 2-D tensors.")
    rows, columns = state.nu.shape
    if state.nu.shape[0] != state.v.shape[0]:
        raise ValueError("TesseraQ: state nu and v must share their output-row dimension.")
    if state.nu.dtype is not torch.float32 or state.v.dtype is not torch.float32:
        raise ValueError("TesseraQ: state nu and v must be float32.")
    if state.hard_mask.dtype is not torch.bool:
        raise ValueError("TesseraQ: state hard_mask must be bool.")
    if state.hard_code.dtype is not torch.int32:
        raise ValueError("TesseraQ: state hard_code must be int32.")
    if state.hard_mask.shape != (rows, columns) or state.hard_code.shape != (rows, columns):
        raise ValueError(f"TesseraQ: state hard_mask/hard_code must match nu shape {(rows, columns)}.")
    device = state.nu.device
    if state.v.device != device or state.hard_mask.device != device or state.hard_code.device != device:
        raise ValueError("TesseraQ: all state tensors must share one device.")
    if not _all_finite_chunked(state.nu) or not _all_finite_chunked(state.v):
        raise ValueError("TesseraQ: state nu and v must be finite.")
    if state.hard_code.numel():
        low, high = torch.aminmax(state.hard_code)
        if int(low) < 0 or int(high) > 1:
            raise ValueError("TesseraQ: state hard_code entries must be 0 or 1.")


def _validate_state(
    state: TesseraQState,
    weight: torch.Tensor,
    grid: TesseraQGrid,
) -> None:
    _validate_state_structure(state)
    rows, columns = weight.shape
    groups = grid.scale.shape[1]
    if state.nu.shape != (rows, columns):
        raise ValueError(f"TesseraQ: state.nu must have shape {(rows, columns)}, got {tuple(state.nu.shape)}.")
    if state.v.shape != (rows, groups):
        raise ValueError(f"TesseraQ: state.v must have shape {(rows, groups)}, got {tuple(state.v.shape)}.")
    if state.nu.device != weight.device:
        raise ValueError("TesseraQ: state tensors must live on the weight device.")


def rounding_activation(x: torch.Tensor, name: str = "rectified") -> torch.Tensor:
    """Map latent rounding variables to ``[0, 1]``.

    ``rectified`` is the clipped affine sigmoid
    ``clip(1.2 * sigmoid(x) - 0.1, 0, 1)``. ``sigmoid`` is the plain
    relaxation. Arithmetic uses FP64 for FP64 inputs and FP32 otherwise.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"TesseraQ: rounding activation input must be a tensor, got {type(x).__name__}.")
    activation = _validate_activation(name)
    if not x.is_floating_point():
        raise ValueError(f"TesseraQ: rounding activation input must be floating point, got {x.dtype}.")
    work = x.to(dtype=_work_dtype(x))
    if activation == "rectified":
        return torch.clamp(1.2 * torch.sigmoid(work) - 0.1, 0.0, 1.0)
    return torch.sigmoid(work)


def rounding_inverse(value: torch.Tensor, name: str = "rectified") -> torch.Tensor:
    """Invert :func:`rounding_activation` for a fractional residual in [0, 1]."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"TesseraQ: rounding inverse input must be a tensor, got {type(value).__name__}.")
    activation = _validate_activation(name)
    if not value.is_floating_point():
        raise ValueError(f"TesseraQ: rounding inverse input must be floating point, got {value.dtype}.")
    work = value.to(dtype=_work_dtype(value))
    if not bool(torch.isfinite(work).all()):
        raise ValueError("TesseraQ: rounding inverse input must be finite.")
    if bool(((work < 0) | (work > 1)).any()):
        raise ValueError("TesseraQ: rounding inverse input must lie in [0, 1].")
    if activation == "rectified":
        # Both denominators are bounded away from zero for r in [0, 1].
        return torch.log(work + 0.1) - torch.log(1.1 - work)
    zero = work <= 0
    one = work >= 1
    safe = torch.where(zero | one, torch.full_like(work, 0.5), work)
    result = torch.log(safe) - torch.log1p(-safe)
    neg_inf = torch.full_like(result, -float("inf"))
    pos_inf = torch.full_like(result, float("inf"))
    result = torch.where(zero, neg_inf, result)
    return torch.where(one, pos_inf, result)


def _rounding_inverse_work(value: torch.Tensor, name: str) -> torch.Tensor:
    """Inverse activation for already finite values in [0, 1]."""
    if name == "rectified":
        return torch.log(value + 0.1) - torch.log(1.1 - value)
    zero = value <= 0
    one = value >= 1
    safe = torch.where(zero | one, torch.full_like(value, 0.5), value)
    result = torch.log(safe) - torch.log1p(-safe)
    neg_inf = torch.full_like(result, -float("inf"))
    pos_inf = torch.full_like(result, float("inf"))
    result = torch.where(zero, neg_inf, result)
    return torch.where(one, pos_inf, result)


def build_grid(
    weight: torch.Tensor,
    bits: int,
    group_size: int,
    scale_floor: float = 1e-5,
    dead_columns: Optional[torch.Tensor] = None,
) -> TesseraQGrid:
    """Fit an asymmetric affine grid over contiguous input-column groups.

    The group range is the real min/max of its elements extended to include
    zero, because integral zero points in ``[0, maxq]`` require the
    representable grid to contain zero. Tail padding never participates.
    Zero-span groups receive an exact reconstruction grid instead of
    saturating at the range floor. The returned scale and zero points are
    FP32 metadata, with integral zero points.
    """
    _validate_weight(weight)
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError(f"TesseraQ: bits must be an integer in [2, 8], got {bits!r}.")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError(f"TesseraQ: group_size must be a positive integer, got {group_size!r}.")
    if isinstance(scale_floor, bool) or not isinstance(scale_floor, (int, float)):
        raise TypeError(f"TesseraQ: scale_floor must be numeric, got {type(scale_floor).__name__}.")
    floor = float(scale_floor)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"TesseraQ: scale_floor must be finite and positive, got {scale_floor!r}.")

    rows, columns = weight.shape
    groups = (columns + group_size - 1) // group_size
    maxq = (1 << bits) - 1
    device = weight.device
    work_dtype = _work_dtype(weight)
    w = weight if weight.dtype == work_dtype else None
    if dead_columns is None:
        dead = None
    else:
        dead = dead_columns.to(device=device, dtype=torch.bool)
        if dead.shape != (columns,):
            raise ValueError(f"TesseraQ: dead_columns must have length {columns}, got {tuple(dead.shape)}.")

    scale = torch.empty((rows, groups), dtype=torch.float32, device=device)
    zero = torch.empty((rows, groups), dtype=torch.float32, device=device)

    for group in range(groups):
        start = group * group_size
        stop = min(start + group_size, columns)
        block = weight[:, start:stop] if w is None else w[:, start:stop]
        if block.dtype != work_dtype:
            block = block.to(dtype=work_dtype)
        dead_slice = None if dead is None else dead[start:stop]
        if dead_slice is not None and bool(dead_slice.any()):
            live_slice = ~dead_slice
            if bool(live_slice.any()):
                live_block = block[:, live_slice]
                lo = live_block.amin(dim=1)
                hi = live_block.amax(dim=1)
            else:
                lo = torch.zeros(rows, dtype=work_dtype, device=device)
                hi = torch.zeros_like(lo)
        else:
            lo = block.amin(dim=1)
            hi = block.amax(dim=1)
        span = hi - lo

        constant = span == 0
        all_zero = constant & (lo == 0)
        positive = constant & (lo > 0)
        negative = constant & (lo < 0)

        # Integral zero points in [0, maxq] force the affine range to cover 0,
        # so non-constant one-sided groups must anchor the opposite bound at 0.
        zeros = torch.zeros_like(lo)
        lo_eff = torch.minimum(lo, zeros)
        hi_eff = torch.maximum(hi, zeros)
        span_eff = hi_eff - lo_eff

        scale_work = torch.clamp(span_eff, min=floor) / float(maxq)
        scale_work = torch.where(positive, lo / float(maxq), scale_work)
        scale_work = torch.where(negative, (-lo) / float(maxq), scale_work)
        scale_work = torch.where(all_zero, torch.ones_like(scale_work), scale_work)
        scale_group = scale_work.to(dtype=torch.float32)

        # Compute zero points from the *stored* FP32 scale so the grid
        # round-trips exactly at the persisted precision.
        stored_scale = scale_group.to(dtype=work_dtype)
        zero_group = torch.round(-lo_eff / stored_scale)
        zero_group = torch.clamp(zero_group, min=0.0, max=float(maxq))
        zero_group = torch.where(all_zero, torch.zeros_like(zero_group), zero_group)
        zero_group = torch.where(positive, torch.zeros_like(zero_group), zero_group)
        zero_group = torch.where(negative, torch.full_like(zero_group, float(maxq)), zero_group)
        scale[:, group] = scale_group
        zero[:, group] = zero_group.to(dtype=torch.float32)

    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError("TesseraQ: build_grid produced non-finite or non-positive scales.")
    if not bool(torch.isfinite(zero).all()) or bool(((zero < 0) | (zero > maxq)).any()):
        raise ValueError("TesseraQ: build_grid produced out-of-range zero points.")

    g_idx = torch.arange(columns, device=device, dtype=torch.int32) // group_size
    return TesseraQGrid(scale=scale, zero=zero, maxq=maxq, g_idx=g_idx.to(torch.int32))


def initialize_state(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    activation: str = "rectified",
) -> TesseraQState:
    """Initialize soft rounding variables so ``soft_dequant`` reproduces weight.

    For unclipped codes, ``nu = inverse(frac(weight / scale))`` and ``v = 0``
    reproduce the source weight. Groups whose zero point saturates cannot
    reproduce out-of-grid values; the caller checks saturation separately.
    """
    _validate_weight(weight)
    activation_name = _validate_activation(activation)
    _validate_grid(grid, weight)
    rows, columns = weight.shape
    layout = _contiguous_group_layout(grid, columns)
    if layout is not None and weight.is_contiguous():
        return _initialize_state_contiguous(weight, grid, activation_name, layout)

    work_dtype = _work_dtype(weight)
    w = weight.to(dtype=work_dtype)
    g_idx = grid.g_idx.to(torch.int64)
    scale_exp = grid.scale.index_select(1, g_idx).to(dtype=work_dtype)
    quotient = w / scale_exp
    if not bool(torch.isfinite(quotient).all()):
        raise ValueError("TesseraQ: quotient is non-finite during state initialization.")
    fraction = quotient - torch.floor(quotient)
    if not bool(torch.isfinite(fraction).all()):
        raise ValueError("TesseraQ: fractional part is non-finite during state initialization.")
    fraction = fraction.clamp(0.0, 1.0)
    if activation_name == "sigmoid":
        eps = torch.finfo(work_dtype).eps
        fraction = fraction.clamp(min=eps, max=1.0 - eps)
    nu_work = rounding_inverse(fraction, activation_name)
    if not bool(torch.isfinite(nu_work).all()):
        raise ValueError("TesseraQ: latent rounding values are non-finite.")
    nu = nu_work.to(dtype=torch.float32)
    if not bool(torch.isfinite(nu).all()):
        raise ValueError("TesseraQ: FP32 latent rounding values are non-finite.")
    v = torch.zeros_like(grid.scale, dtype=torch.float32)
    hard_mask = torch.zeros_like(weight, dtype=torch.bool)
    hard_code = torch.zeros_like(weight, dtype=torch.int32)
    return TesseraQState(nu=nu, v=v, hard_mask=hard_mask, hard_code=hard_code)


def _initialize_state_contiguous(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    activation: str,
    layout: Tuple[int, int, int],
) -> TesseraQState:
    rows, columns = weight.shape
    device = weight.device
    work_dtype = _work_dtype(weight)
    group_size, full_groups, tail = layout
    scale_grid = grid.scale
    nu = torch.empty((rows, columns), dtype=torch.float32, device=device)
    hard_mask = torch.zeros((rows, columns), dtype=torch.bool, device=device)
    hard_code = torch.zeros((rows, columns), dtype=torch.int32, device=device)
    nu_view = _strided_group_view(nu, rows, columns, full_groups, group_size) if full_groups else None
    weight_view = _strided_group_view(weight, rows, columns, full_groups, group_size) if full_groups else None
    bad_quotient = bad_fraction = bad_latent = bad_fp32 = None
    for is_tail, g0, g1, start, stop in _iter_group_chunks(layout, rows, columns, budget=_ONESHOT_CHUNK_ELEMENTS):
        if is_tail:
            block = weight[:, start:stop]
            if block.dtype != work_dtype:
                block = block.to(dtype=work_dtype)
            scale = scale_grid[:, g0:g1].to(dtype=work_dtype)
        else:
            block = weight_view[:, g0:g1, :]
            if block.dtype != work_dtype:
                block = block.to(dtype=work_dtype)
            scale = scale_grid[:, g0:g1].to(dtype=work_dtype).unsqueeze(-1)
        nu_chunk, flags = _initialize_state_chunk(block, scale, activation, work_dtype)
        bad_quotient = _flag_or(bad_quotient, flags[0])
        bad_fraction = _flag_or(bad_fraction, flags[1])
        bad_latent = _flag_or(bad_latent, flags[2])
        bad_fp32 = _flag_or(bad_fp32, flags[3])
        if is_tail:
            nu[:, start:stop] = nu_chunk
        else:
            nu_view[:, g0:g1, :] = nu_chunk
        del nu_chunk
    _raise_initialization_errors(bad_quotient, bad_fraction, bad_latent, bad_fp32)
    v = torch.zeros_like(grid.scale, dtype=torch.float32)
    return TesseraQState(nu=nu, v=v, hard_mask=hard_mask, hard_code=hard_code)


def _flag_or(flag, part):
    if flag is None:
        return part
    return flag | part


def _raise_initialization_errors(bad_quotient, bad_fraction, bad_latent, bad_fp32) -> None:
    if bad_quotient is None:
        return
    any_bad = bad_quotient | bad_fraction | bad_latent | bad_fp32
    if not bool(any_bad):
        return
    if bool(bad_quotient):
        raise ValueError("TesseraQ: quotient is non-finite during state initialization.")
    if bool(bad_fraction):
        raise ValueError("TesseraQ: fractional part is non-finite during state initialization.")
    if bool(bad_latent):
        raise ValueError("TesseraQ: latent rounding values are non-finite.")
    raise ValueError("TesseraQ: FP32 latent rounding values are non-finite.")


def _initialize_state_chunk(
    block: torch.Tensor,
    scale: torch.Tensor,
    activation: str,
    work_dtype: torch.dtype,
):
    quotient = block / scale
    bad_quotient = ~torch.isfinite(quotient).all()
    floor = torch.floor(quotient)
    quotient.sub_(floor)
    del floor
    fraction = quotient
    bad_fraction = ~torch.isfinite(fraction).all()
    fraction.clamp_(0.0, 1.0)
    if activation == "sigmoid":
        eps = torch.finfo(work_dtype).eps
        fraction.clamp_(min=eps, max=1.0 - eps)
    nu_work = _rounding_inverse_work(fraction, activation)
    bad_latent = ~torch.isfinite(nu_work).all()
    nu_chunk = nu_work.to(dtype=torch.float32)
    bad_fp32 = ~torch.isfinite(nu_chunk).all()
    return nu_chunk, (bad_quotient, bad_fraction, bad_latent, bad_fp32)


def _alpha_and_factor(
    state: TesseraQState,
    grid: TesseraQGrid,
    weight: torch.Tensor,
    activation: str,
    use_scale_factor: bool,
    scale_exp: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    work_dtype = _work_dtype(weight)
    nu = state.nu.to(dtype=work_dtype)
    soft_alpha = rounding_activation(nu, activation)
    hard_alpha = state.hard_code.to(dtype=work_dtype)
    alpha = torch.where(state.hard_mask, hard_alpha, soft_alpha)
    if use_scale_factor:
        v = state.v.to(dtype=work_dtype)
        factor = 2.0 * rounding_activation(v, activation)
        factor_exp = factor.index_select(1, grid.g_idx.to(torch.int64))
    else:
        factor_exp = torch.ones_like(scale_exp)
    return alpha, factor_exp


def _factor_groups(
    v: torch.Tensor,
    activation: str,
    work_dtype: torch.dtype,
) -> torch.Tensor:
    """Return ``2 * h(v)`` per group without mutating ``v``."""
    factor = v.to(dtype=work_dtype).clone()
    torch.sigmoid(factor, out=factor)
    if activation == "rectified":
        factor.mul_(1.2).sub_(0.1).clamp_(0.0, 1.0)
    return factor.mul_(2.0)


def _soft_dequant_general(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    state: TesseraQState,
    activation: str,
    use_scale_factor: bool,
) -> torch.Tensor:
    work_dtype = _work_dtype(weight)
    w = weight.to(dtype=work_dtype)
    scale_exp, zero_exp = _expand_grid(grid, work_dtype)
    alpha, factor = _alpha_and_factor(state, grid, weight, activation, use_scale_factor, scale_exp)
    code = torch.floor(w / scale_exp) + alpha + zero_exp
    code = torch.clamp(code, min=0.0, max=float(grid.maxq))
    return scale_exp * factor * (code - zero_exp)


def _soft_dequant_fast_eligible(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    state: TesseraQState,
) -> bool:
    if weight.requires_grad or grid.scale.requires_grad or grid.zero.requires_grad:
        return False
    if state.hard_mask.requires_grad or state.hard_code.requires_grad:
        return False
    return (
        weight.is_contiguous()
        and state.nu.is_contiguous()
        and state.v.is_contiguous()
        and state.hard_mask.is_contiguous()
        and state.hard_code.is_contiguous()
    )


class _SoftDequantContiguous(torch.autograd.Function):
    """Group-broadcast fake quant that stores only tensor references for backward.

    Forward and backward use bounded group chunks so no full expanded
    scale/zero, alpha, code or decoded intermediate is materialized.  The
    output plane and integer-code state remain the only full-weight tensors.
    """

    @staticmethod
    def forward(
        ctx,
        weight: torch.Tensor,
        scale: torch.Tensor,
        zero: torch.Tensor,
        nu: torch.Tensor,
        v: torch.Tensor,
        hard_mask: torch.Tensor,
        hard_code: torch.Tensor,
        layout: Tuple[int, int, int],
        maxq: int,
        activation: str,
        use_scale_factor: bool,
    ) -> torch.Tensor:
        rows, columns = weight.shape
        work_dtype = _work_dtype(weight)
        group_size, full_groups, tail = layout
        out = torch.empty((rows, columns), dtype=work_dtype, device=weight.device)
        weight_work = weight if weight.dtype == work_dtype else weight.to(dtype=work_dtype)
        nu_work = nu if nu.dtype == work_dtype else nu.to(dtype=work_dtype)
        scale_work = scale.to(dtype=work_dtype)
        zero_work = zero.to(dtype=work_dtype) if zero.dtype != work_dtype else zero
        factor_groups = _factor_groups(v, activation, work_dtype) if use_scale_factor else torch.ones_like(scale_work)
        weight_view = _strided_group_view(weight_work, rows, columns, full_groups, group_size) if full_groups else None
        nu_view = _strided_group_view(nu_work, rows, columns, full_groups, group_size) if full_groups else None
        mask_view = _strided_group_view(hard_mask, rows, columns, full_groups, group_size) if full_groups else None
        code_view = _strided_group_view(hard_code, rows, columns, full_groups, group_size) if full_groups else None
        out_view = _strided_group_view(out, rows, columns, full_groups, group_size) if full_groups else None
        for is_tail, g0, g1, start, stop in _iter_group_chunks(layout, rows, columns):
            if is_tail:
                w_c = weight_work[:, start:stop]
                sc = scale_work[:, g0:g1]
                zc = zero_work[:, g0:g1]
                f_c = factor_groups[:, g0:g1]
                nu_c = nu_work[:, start:stop]
                mask_c = hard_mask[:, start:stop]
                hard_c = hard_code[:, start:stop]
            else:
                w_c = weight_view[:, g0:g1, :]
                sc = scale_work[:, g0:g1].unsqueeze(-1)
                zc = zero_work[:, g0:g1].unsqueeze(-1)
                f_c = factor_groups[:, g0:g1].unsqueeze(-1)
                nu_c = nu_view[:, g0:g1, :]
                mask_c = mask_view[:, g0:g1, :]
                hard_c = code_view[:, g0:g1, :]
            code = w_c / sc
            code.floor_()
            alpha = torch.sigmoid(nu_c)
            if activation == "rectified":
                alpha.mul_(1.2).sub_(0.1).clamp_(0.0, 1.0)
            hard_pos = mask_c & (hard_c != 0)
            alpha.masked_fill_(hard_pos, 1.0)
            hard_neg = mask_c ^ hard_pos
            alpha.masked_fill_(hard_neg, 0.0)
            del hard_pos, hard_neg
            code.add_(alpha)
            code.add_(zc)
            code.clamp_(0.0, float(maxq))
            sf = sc * f_c
            code.sub_(zc)
            code.mul_(sf)
            if is_tail:
                out[:, start:stop].copy_(code)
            else:
                out_view[:, g0:g1, :].copy_(code)
            del code, alpha, sf
        ctx.save_for_backward(weight, scale, zero, nu, v, hard_mask, hard_code)
        ctx.layout = layout
        ctx.maxq = maxq
        ctx.activation = activation
        ctx.use_scale_factor = use_scale_factor
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight, scale, zero, nu, v, hard_mask, hard_code = ctx.saved_tensors
        rows, columns = weight.shape
        work_dtype = _work_dtype(weight)
        layout = ctx.layout
        group_size, full_groups, tail = layout
        maxq = ctx.maxq
        activation = ctx.activation
        use_scale_factor = ctx.use_scale_factor
        needs_nu, needs_v = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        if not needs_nu and not (needs_v and use_scale_factor):
            return (None,) * 11
        grad_nu = torch.empty_like(nu) if needs_nu else None
        grad_v = (
            torch.empty((rows, scale.shape[1]), dtype=torch.float32, device=weight.device)
            if needs_v and use_scale_factor
            else None
        )
        weight_work = weight if weight.dtype == work_dtype else weight.to(dtype=work_dtype, copy=False)
        nu_work = nu if nu.dtype == work_dtype else nu.to(dtype=work_dtype, copy=False)
        scale_work = scale.to(dtype=work_dtype, copy=False)
        zero_work = zero.to(dtype=work_dtype, copy=False)
        grad_out = grad_output.contiguous()
        if use_scale_factor:
            factor_groups = _factor_groups(v, activation, work_dtype)
            sig_v = torch.sigmoid(v.to(dtype=work_dtype, copy=False))
            if activation == "rectified":
                pre_v = sig_v * 1.2
                pre_v.sub_(0.1)
                act_mask_v = (pre_v > 0.0) & (pre_v < 1.0)
                del pre_v
            else:
                act_mask_v = None
        else:
            factor_groups = torch.ones_like(scale_work)
            sig_v = None
            act_mask_v = None
        weight_view = _strided_group_view(weight_work, rows, columns, full_groups, group_size) if full_groups else None
        nu_view = _strided_group_view(nu_work, rows, columns, full_groups, group_size) if full_groups else None
        mask_view = _strided_group_view(hard_mask, rows, columns, full_groups, group_size) if full_groups else None
        code_view = _strided_group_view(hard_code, rows, columns, full_groups, group_size) if full_groups else None
        grad_nu_view = (
            _strided_group_view(grad_nu, rows, columns, full_groups, group_size)
            if full_groups and grad_nu is not None
            else None
        )
        grad_out_view = _strided_group_view(grad_out, rows, columns, full_groups, group_size) if full_groups else None
        for is_tail, g0, g1, start, stop in _iter_group_chunks(layout, rows, columns):
            if is_tail:
                w_c = weight_work[:, start:stop]
                sc = scale_work[:, g0:g1]
                zc = zero_work[:, g0:g1]
                f_c = factor_groups[:, g0:g1]
                nu_c = nu_work[:, start:stop]
                mask_c = hard_mask[:, start:stop]
                hard_c = hard_code[:, start:stop]
                go_c = grad_out[:, start:stop]
            else:
                w_c = weight_view[:, g0:g1, :]
                sc = scale_work[:, g0:g1].unsqueeze(-1)
                zc = zero_work[:, g0:g1].unsqueeze(-1)
                f_c = factor_groups[:, g0:g1].unsqueeze(-1)
                nu_c = nu_view[:, g0:g1, :]
                mask_c = mask_view[:, g0:g1, :]
                hard_c = code_view[:, g0:g1, :]
                go_c = grad_out_view[:, g0:g1, :]
            code = w_c / sc
            code.floor_()
            alpha = torch.sigmoid(nu_c)
            if activation == "rectified":
                alpha.mul_(1.2).sub_(0.1).clamp_(0.0, 1.0)
            hard_pos = mask_c & (hard_c != 0)
            alpha.masked_fill_(hard_pos, 1.0)
            hard_neg = mask_c ^ hard_pos
            alpha.masked_fill_(hard_neg, 0.0)
            del hard_pos, hard_neg
            code.add_(alpha)
            code.add_(zc)
            code.clamp_(0.0, float(maxq))
            inside = (code > 0.0) & (code < float(maxq))
            code.sub_(zc)
            sf = sc * f_c
            g = go_c * sf
            if needs_v and use_scale_factor:
                code.mul_(go_c)
                code.mul_(sc)
                if is_tail:
                    g_factor = code.sum(dim=1, keepdim=True)
                else:
                    g_factor = code.sum(dim=-1)
                gv = g_factor * 2.0
                if activation == "rectified":
                    gv.masked_fill_(~act_mask_v[:, g0:g1], 0.0)
                    gv.mul_(1.2)
                gv.mul_(sig_v[:, g0:g1])
                gv.mul_(1.0 - sig_v[:, g0:g1])
                grad_v[:, g0:g1] = gv.to(dtype=torch.float32)
                del g_factor, gv
            del code, alpha
            if needs_nu:
                g.masked_fill_(~inside, 0.0)
                g.masked_fill_(mask_c, 0.0)
                sig = torch.sigmoid(nu_c)
                if activation == "rectified":
                    pre_act = sig * 1.2
                    pre_act.sub_(0.1)
                    act_inside = (pre_act > 0.0) & (pre_act < 1.0)
                    del pre_act
                    g.masked_fill_(~act_inside, 0.0)
                    del act_inside
                    g.mul_(1.2)
                g.mul_(sig)
                sig.sub_(1.0).neg_()
                g.mul_(sig)
                del sig
                g_f32 = g if g.dtype == torch.float32 else g.to(dtype=torch.float32)
                if is_tail:
                    grad_nu[:, start:stop] = g_f32
                else:
                    grad_nu_view[:, g0:g1, :] = g_f32
                del g_f32
            del g, inside
        return (None, None, None, grad_nu, grad_v, None, None, None, None, None, None)


def soft_dequant(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    state: TesseraQState,
    activation: str = "rectified",
    use_scale_factor: bool = True,
) -> torch.Tensor:
    """Differentiable fake quantization for block reconstruction training.

    Soft elements use ``h(nu)``; hardened elements use their stored binary
    code and receive zero gradient. The dequantization factor is
    ``2 * h(v)`` when enabled and ``1`` otherwise.
    """
    _validate_weight(weight)
    activation_name = _validate_activation(activation)
    _validate_grid(grid, weight)
    _validate_state(state, weight, grid)
    if not isinstance(use_scale_factor, bool):
        raise TypeError("TesseraQ: use_scale_factor must be a boolean.")
    return _soft_dequant_impl(weight, grid, state, activation_name, use_scale_factor)


def _soft_dequant_impl(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    state: TesseraQState,
    activation: str,
    use_scale_factor: bool,
    layout: Optional[Tuple[int, int, int]] = None,
) -> torch.Tensor:
    if layout is None:
        layout = _contiguous_group_layout(grid, weight.shape[1])
    if layout is not None and _soft_dequant_fast_eligible(weight, grid, state):
        return _SoftDequantContiguous.apply(
            weight,
            grid.scale,
            grid.zero,
            state.nu,
            state.v,
            state.hard_mask,
            state.hard_code,
            layout,
            grid.maxq,
            activation,
            use_scale_factor,
        )
    return _soft_dequant_general(weight, grid, state, activation, use_scale_factor)


def _soft_dequant_unchecked(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    state: TesseraQState,
    activation: str,
    use_scale_factor: bool,
    layout: Optional[Tuple[int, int, int]] = None,
) -> torch.Tensor:
    """Internal fast path for processor-built grids and states."""
    activation_name = _validate_activation(activation)
    return _soft_dequant_impl(weight, grid, state, activation_name, use_scale_factor, layout)


def _hardening_scores_unchecked(state: TesseraQState, activation: str) -> torch.Tensor:
    score = torch.sigmoid(state.nu)
    if activation == "rectified":
        score.mul_(1.2).sub_(0.1).clamp_(0.0, 1.0)
    score.sub_(0.5).abs_()
    score.masked_fill_(state.hard_mask, 0.5)
    return score


def hardening_scores(
    state: TesseraQState,
    activation: str = "rectified",
) -> torch.Tensor:
    """Return ``|alpha - 0.5|`` per weight; hard elements score 0.5."""
    _validate_state_structure(state)
    activation_name = _validate_activation(activation)
    return _hardening_scores_unchecked(state, activation_name)


def _stable_quantile(values: torch.Tensor, q: float) -> torch.Tensor:
    """Return the linearly interpolated quantile value of ``values``.

    Equal scores produce the same threshold value, so no index tie-break can
    change the selected set.  On CPU, ``torch.kthvalue`` returns the exact
    order statistic without allocating the sorted value/index planes; on CUDA
    the stable sort is materially faster and is used with the same values.
    """
    flat = values.reshape(-1)
    count = int(flat.numel())
    if count == 0:
        raise ValueError("TesseraQ: cannot take a quantile of an empty tensor.")
    if flat.device.type != "cpu":
        ordered = torch.sort(flat, stable=True).values
        if count == 1:
            return ordered[0]
        position = float(q) * (count - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if upper == lower:
            return ordered[lower]
        fraction = position - lower
        return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction
    if count == 1:
        return torch.kthvalue(flat, 1).values
    position = float(q) * (count - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    lower_value = torch.kthvalue(flat, lower + 1).values
    if upper == lower:
        return lower_value
    upper_value = torch.kthvalue(flat, upper + 1).values
    fraction = position - lower
    return lower_value * (1.0 - fraction) + upper_value * fraction


def _select_hardening_impl(
    state: TesseraQState,
    threshold_q: float,
    direction: str,
    activation: str,
    *,
    copy_state: bool,
) -> TesseraQState:
    scores = _hardening_scores_unchecked(state, activation)
    q = float(threshold_q)
    threshold = _stable_quantile(scores, q if direction == "high_score" else 1.0 - q)
    if direction == "high_score":
        eligible = scores > threshold
    else:
        eligible = scores < threshold
    del scores
    newly = eligible & ~state.hard_mask
    sign = state.nu > 0
    if copy_state:
        hard_mask = state.hard_mask | eligible
        hard_code = state.hard_code.clone()
    else:
        hard_mask = state.hard_mask
        hard_code = state.hard_code
        hard_mask.logical_or_(eligible)
    hard_code.masked_fill_(newly & sign, 1)
    hard_code.masked_fill_(newly & ~sign, 0)
    if copy_state:
        return replace(state, hard_mask=hard_mask, hard_code=hard_code)
    return state


def _select_hardening_inplace_unchecked(
    state: TesseraQState,
    threshold_q: float,
    direction: str,
    activation: str,
) -> TesseraQState:
    """Mutate hardening masks in place for processor-owned state."""
    return _select_hardening_impl(state, threshold_q, direction, activation, copy_state=False)


def select_hardening(
    state: TesseraQState,
    threshold_q: float,
    direction: str = "high_score",
    activation: str = "rectified",
) -> TesseraQState:
    """Freeze a deterministic fraction of soft rounding variables.

    ``threshold_q`` follows the reference schedule: the high-score direction
    freezes scores strictly above ``quantile(threshold_q)`` and the low-score
    direction freezes scores strictly below ``quantile(1 - threshold_q)``.
    Equal scores at the threshold remain soft; already hard entries keep their
    code. Quantiles use linear interpolation over order statistics.
    """
    _validate_state_structure(state)
    if isinstance(threshold_q, bool) or not isinstance(threshold_q, (int, float)):
        raise TypeError(f"TesseraQ: threshold_q must be numeric, got {type(threshold_q).__name__}.")
    q = float(threshold_q)
    if not math.isfinite(q) or not 0.0 <= q <= 1.0:
        raise ValueError(f"TesseraQ: threshold_q must lie in [0, 1], got {threshold_q!r}.")
    if direction not in _DIRECTIONS:
        raise ValueError(f"TesseraQ: direction must be one of {_DIRECTIONS}, got {direction!r}.")
    activation_name = _validate_activation(activation)
    return _select_hardening_impl(state, q, direction, activation_name, copy_state=True)


def fold_scale(
    scale: torch.Tensor,
    v: torch.Tensor,
    activation: str = "rectified",
    use_scale_factor: bool = True,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Fold the learned dequantization factor into the stored scale.

    The folded scale must stay finite, strictly positive and representable in
    ``dtype``; overflow to infinity and underflow to zero are rejected. Finite
    subnormal values are accepted.
    """
    if not isinstance(scale, torch.Tensor) or not isinstance(v, torch.Tensor):
        raise TypeError("TesseraQ: scale and v must be tensors.")
    if scale.shape != v.shape:
        raise ValueError(f"TesseraQ: scale and v shapes must match, got {tuple(scale.shape)} vs {tuple(v.shape)}.")
    if not scale.is_floating_point() or not v.is_floating_point():
        raise ValueError("TesseraQ: scale and v must be floating point.")
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError(f"TesseraQ: dtype must be a floating torch dtype, got {dtype!r}.")
    if not isinstance(use_scale_factor, bool):
        raise TypeError("TesseraQ: use_scale_factor must be a boolean.")
    activation_name = _validate_activation(activation)
    if not bool(torch.isfinite(scale).all()):
        raise ValueError("TesseraQ: scale must be finite.")
    if bool((scale <= 0).any()):
        raise ValueError("TesseraQ: scale must be strictly positive.")
    if not bool(torch.isfinite(v).all()):
        raise ValueError("TesseraQ: v must be finite.")
    if scale.device != v.device:
        raise ValueError("TesseraQ: scale and v must share a device.")
    work_dtype = torch.float64 if scale.dtype == torch.float64 or v.dtype == torch.float64 else torch.float32
    scale_work = scale.to(dtype=work_dtype)
    if use_scale_factor:
        factor = 2.0 * rounding_activation(v.to(dtype=work_dtype), activation_name)
    else:
        factor = torch.ones_like(scale_work)
    raw = scale_work * factor
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("TesseraQ: folded scale is non-finite before storage.")
    if bool((raw <= 0).any()):
        raise ValueError("TesseraQ: folded scale is non-positive before storage.")
    stored = raw.to(dtype=dtype)
    if not bool(torch.isfinite(stored).all()):
        raise ValueError(f"TesseraQ: folded scale overflows {dtype}; reject export.")
    if bool((stored == 0).any()):
        raise ValueError(f"TesseraQ: folded scale underflows to zero in {dtype}; reject export.")
    return stored


def _finalize_general(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    state: TesseraQState,
    activation_name: str,
    use_scale_factor: bool,
    scale_dtype: torch.dtype,
    loss_before_value: float,
    loss_after_value: float,
    scale: torch.Tensor,
    zero: torch.Tensor,
) -> TesseraQResult:
    work_dtype = _work_dtype(weight)
    w = weight.to(dtype=work_dtype)
    scale_exp, zero_exp = _expand_grid(grid, work_dtype)
    hard_alpha = torch.where(
        state.hard_mask,
        state.hard_code.to(dtype=work_dtype),
        (state.nu > 0).to(dtype=work_dtype),
    )
    code_float = torch.floor(w / scale_exp) + hard_alpha + zero_exp
    code_float = torch.clamp(code_float, min=0.0, max=float(grid.maxq))
    if not bool(torch.isfinite(code_float).all()):
        raise ValueError("TesseraQ: final codes are non-finite.")
    codes = torch.round(code_float).to(dtype=torch.int32)

    zeros = torch.round(zero).to(dtype=torch.int32)
    scales = fold_scale(
        scale,
        state.v,
        activation=activation_name,
        use_scale_factor=use_scale_factor,
        dtype=scale_dtype,
    )
    g_idx = grid.g_idx.to(dtype=torch.int32)
    g_idx_long = g_idx.to(torch.int64)
    folded_exp = scales.index_select(1, g_idx_long).to(dtype=torch.float32)
    zero_exp_i = zeros.index_select(1, g_idx_long).to(dtype=torch.float32)
    dequantized = folded_exp * (codes.to(dtype=torch.float32) - zero_exp_i)
    if not bool(torch.isfinite(dequantized).all()):
        raise ValueError("TesseraQ: dequantized reconstruction is non-finite.")
    return TesseraQResult(
        codes=codes,
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        dequantized=dequantized,
        loss_before=loss_before_value,
        loss_after=loss_after_value,
    )


def _finalize_contiguous(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    state: TesseraQState,
    activation_name: str,
    use_scale_factor: bool,
    scale_dtype: torch.dtype,
    loss_before_value: float,
    loss_after_value: float,
    scale: torch.Tensor,
    zero: torch.Tensor,
    layout: Tuple[int, int, int],
) -> TesseraQResult:
    rows, columns = weight.shape
    device = weight.device
    work_dtype = _work_dtype(weight)
    group_size, full_groups, tail = layout
    maxq = float(grid.maxq)
    codes = torch.empty((rows, columns), dtype=torch.int32, device=device)
    weight_work = weight if weight.dtype == work_dtype else weight.to(dtype=work_dtype)
    weight_view = _strided_group_view(weight_work, rows, columns, full_groups, group_size) if full_groups else None
    nu_view = _strided_group_view(state.nu, rows, columns, full_groups, group_size) if full_groups else None
    mask_view = _strided_group_view(state.hard_mask, rows, columns, full_groups, group_size) if full_groups else None
    hard_view = _strided_group_view(state.hard_code, rows, columns, full_groups, group_size) if full_groups else None
    codes_view = _strided_group_view(codes, rows, columns, full_groups, group_size) if full_groups else None
    scale_grid = grid.scale
    zero_grid = grid.zero
    bad_codes = None
    for is_tail, g0, g1, start, stop in _iter_group_chunks(layout, rows, columns, budget=_ONESHOT_CHUNK_ELEMENTS):
        if is_tail:
            w_c = weight_work[:, start:stop]
            nu_c = state.nu[:, start:stop].to(dtype=work_dtype)
            mask_c = state.hard_mask[:, start:stop]
            hard_c = state.hard_code[:, start:stop]
            sc = scale_grid[:, g0:g1].to(dtype=work_dtype)
            zc = zero_grid[:, g0:g1].to(dtype=work_dtype)
        else:
            w_c = weight_view[:, g0:g1, :]
            nu_c = nu_view[:, g0:g1, :].to(dtype=work_dtype)
            mask_c = mask_view[:, g0:g1, :]
            hard_c = hard_view[:, g0:g1, :]
            sc = scale_grid[:, g0:g1].to(dtype=work_dtype).unsqueeze(-1)
            zc = zero_grid[:, g0:g1].to(dtype=work_dtype).unsqueeze(-1)
        hard_alpha = torch.where(
            mask_c,
            hard_c.to(dtype=work_dtype),
            (nu_c > 0).to(dtype=work_dtype),
        )
        code_float = torch.floor(w_c / sc) + hard_alpha + zc
        code_float = torch.clamp(code_float, min=0.0, max=maxq)
        part_bad = ~torch.isfinite(code_float).all()
        bad_codes = part_bad if bad_codes is None else bad_codes | part_bad
        codes_c = torch.round(code_float).to(dtype=torch.int32)
        if is_tail:
            codes[:, start:stop] = codes_c
        else:
            codes_view[:, g0:g1, :] = codes_c
        del code_float, hard_alpha, codes_c
    if bad_codes is not None and bool(bad_codes):
        raise ValueError("TesseraQ: final codes are non-finite.")

    zeros = torch.round(zero).to(dtype=torch.int32)
    scales = fold_scale(
        scale,
        state.v,
        activation=activation_name,
        use_scale_factor=use_scale_factor,
        dtype=scale_dtype,
    )
    g_idx = grid.g_idx.to(dtype=torch.int32)
    dequantized = torch.empty((rows, columns), dtype=torch.float32, device=device)
    folded_f32 = scales.to(dtype=torch.float32)
    zeros_f32 = zeros.to(dtype=torch.float32)
    dequant_view = _strided_group_view(dequantized, rows, columns, full_groups, group_size) if full_groups else None
    bad_dequant = None
    for is_tail, g0, g1, start, stop in _iter_group_chunks(layout, rows, columns, budget=_ONESHOT_CHUNK_ELEMENTS):
        if is_tail:
            codes_c = codes[:, start:stop]
            deq_c = folded_f32[:, g0:g1] * (codes_c.to(dtype=torch.float32) - zeros_f32[:, g0:g1])
            part_bad = ~torch.isfinite(deq_c).all()
            bad_dequant = part_bad if bad_dequant is None else bad_dequant | part_bad
            dequantized[:, start:stop] = deq_c
            del deq_c
        else:
            codes_c = codes_view[:, g0:g1, :]
            deq_c = folded_f32[:, g0:g1].unsqueeze(-1) * (
                codes_c.to(dtype=torch.float32) - zeros_f32[:, g0:g1].unsqueeze(-1)
            )
            part_bad = ~torch.isfinite(deq_c).all()
            bad_dequant = part_bad if bad_dequant is None else bad_dequant | part_bad
            dequant_view[:, g0:g1, :] = deq_c
            del deq_c, codes_c
    if bad_dequant is not None and bool(bad_dequant):
        raise ValueError("TesseraQ: dequantized reconstruction is non-finite.")
    return TesseraQResult(
        codes=codes,
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        dequantized=dequantized,
        loss_before=loss_before_value,
        loss_after=loss_after_value,
    )


def finalize(
    weight: torch.Tensor,
    grid: TesseraQGrid,
    state: TesseraQState,
    activation: str = "rectified",
    use_scale_factor: bool = True,
    scale_dtype: torch.dtype = torch.float16,
    loss_before: float = 0.0,
    loss_after: float = 0.0,
) -> TesseraQResult:
    """Harden every rounding variable and export exact integer codes.

    Codes are computed directly from the source quotient and the final binary
    rounding (already-hard entries keep their stored code); the folded scale
    is never used to recompute them.
    """
    _validate_weight(weight)
    activation_name = _validate_activation(activation)
    scale, zero = _validate_grid(grid, weight)
    _validate_state(state, weight, grid)
    if not isinstance(use_scale_factor, bool):
        raise TypeError("TesseraQ: use_scale_factor must be a boolean.")
    if not isinstance(scale_dtype, torch.dtype) or not scale_dtype.is_floating_point:
        raise ValueError(f"TesseraQ: scale_dtype must be a floating torch dtype, got {scale_dtype!r}.")
    try:
        loss_before_value = float(loss_before)
        loss_after_value = float(loss_after)
    except (TypeError, ValueError) as exc:
        raise TypeError("TesseraQ: loss values must be numeric.") from exc
    if not math.isfinite(loss_before_value) or not math.isfinite(loss_after_value):
        raise ValueError("TesseraQ: loss values must be finite.")

    layout = _contiguous_group_layout(grid, weight.shape[1])
    if (
        layout is not None
        and weight.is_contiguous()
        and state.nu.is_contiguous()
        and state.hard_mask.is_contiguous()
        and state.hard_code.is_contiguous()
    ):
        return _finalize_contiguous(
            weight,
            grid,
            state,
            activation_name,
            use_scale_factor,
            scale_dtype,
            loss_before_value,
            loss_after_value,
            scale,
            zero,
            layout,
        )
    return _finalize_general(
        weight,
        grid,
        state,
        activation_name,
        use_scale_factor,
        scale_dtype,
        loss_before_value,
        loss_after_value,
        scale,
        zero,
    )


__all__ = [
    "TesseraQGrid",
    "TesseraQResult",
    "TesseraQState",
    "build_grid",
    "finalize",
    "fold_scale",
    "hardening_scores",
    "initialize_state",
    "rounding_activation",
    "rounding_inverse",
    "select_hardening",
    "soft_dequant",
]
