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


def _validate_weight(weight: torch.Tensor, *, name: str = "weight") -> None:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"TesseraQ: {name} must be a torch.Tensor.")
    if weight.ndim != 2:
        raise ValueError(f"TesseraQ: {name} must be 2-D [out, in], got shape {tuple(weight.shape)}.")
    if weight.numel() == 0:
        raise ValueError(f"TesseraQ: {name} must be nonempty, got shape {tuple(weight.shape)}.")
    if not weight.is_floating_point():
        raise ValueError(f"TesseraQ: {name} must be floating point, got {weight.dtype}.")
    if not bool(torch.isfinite(weight).all()):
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
    if not bool(torch.isfinite(state.nu).all()) or not bool(torch.isfinite(state.v).all()):
        raise ValueError("TesseraQ: state nu and v must be finite.")
    if bool(((state.hard_code < 0) | (state.hard_code > 1)).any()):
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
    w = weight.to(dtype=work_dtype)
    if dead_columns is None:
        dead = None
    else:
        dead = dead_columns.to(device=device, dtype=torch.bool)
        if dead.shape != (columns,):
            raise ValueError(
                f"TesseraQ: dead_columns must have length {columns}, got {tuple(dead.shape)}."
            )

    scale = torch.empty((rows, groups), dtype=torch.float32, device=device)
    zero = torch.empty((rows, groups), dtype=torch.float32, device=device)

    for group in range(groups):
        start = group * group_size
        stop = min(start + group_size, columns)
        block = w[:, start:stop]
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
    work_dtype = _work_dtype(weight)
    w = weight.to(dtype=work_dtype)
    scale_exp, _ = _expand_grid(grid, work_dtype)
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
    work_dtype = _work_dtype(weight)
    w = weight.to(dtype=work_dtype)
    scale_exp, zero_exp = _expand_grid(grid, work_dtype)
    alpha, factor = _alpha_and_factor(state, grid, weight, activation_name, use_scale_factor, scale_exp)
    code = torch.floor(w / scale_exp) + alpha + zero_exp
    code = torch.clamp(code, min=0.0, max=float(grid.maxq))
    return scale_exp * factor * (code - zero_exp)


def hardening_scores(
    state: TesseraQState,
    activation: str = "rectified",
) -> torch.Tensor:
    """Return ``|alpha - 0.5|`` per weight; hard elements score 0.5."""
    _validate_state_structure(state)
    activation_name = _validate_activation(activation)
    nu = state.nu.to(dtype=_work_dtype(state.nu))
    alpha = rounding_activation(nu, activation_name)
    score = torch.abs(alpha - 0.5)
    return torch.where(state.hard_mask, torch.full_like(score, 0.5), score)


def _stable_quantile(values: torch.Tensor, q: float) -> torch.Tensor:
    flat = values.reshape(-1)
    count = int(flat.numel())
    if count == 0:
        raise ValueError("TesseraQ: cannot take a quantile of an empty tensor.")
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
    code. Quantiles use stable sorting and linear interpolation.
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
    scores = hardening_scores(state, activation_name)
    threshold = _stable_quantile(scores, q if direction == "high_score" else 1.0 - q)
    if direction == "high_score":
        eligible = scores > threshold
    else:
        eligible = scores < threshold
    newly = (~state.hard_mask) & eligible
    new_code = (state.nu > 0).to(dtype=torch.int32)
    hard_code = torch.where(newly, new_code, state.hard_code)
    hard_mask = state.hard_mask | newly
    return replace(state, hard_mask=hard_mask, hard_code=hard_code)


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
