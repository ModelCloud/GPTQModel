# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room ReCast block-wise weight shaping and prefix rescaling math.

The implementation follows the paper equations (4), (7)-(13) and Algorithm 1:
grid initialization uses the input-energy-weighted round-to-nearest error,
weight shaping minimizes a token-balanced reconstruction loss plus the
input-energy-weighted grid-attraction penalty, and the final codes come from
RTN or a fixed-grid GPTQ pass.  No author code was used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from ..utils.rocm import quant_blas_backend
from ..utils.torch import tf32_high_precision_guard
from ..utils.torch_linalg import cholesky_upper
from . import recast_codec as codec
from .gptq import _propagate_block_error


RECAST_MODES: Tuple[str, ...] = ("signed", "asymmetric", "ternary")
RECAST_SUPPORTED_BITS: Tuple[int, ...] = (2, 3, 4)
RECAST_LAYOUT_ID = getattr(codec, "LAYOUT_ID", "recast-uniform-v1")
RECAST_MIN_SCALE = 2.0 ** -24  # Smallest positive FP16 subnormal.
RECAST_MAX_SCALE = torch.finfo(torch.float16).max
_GPTQ_BLOCK_SIZE = 128
# Bound the per-chunk scratch used by the differentiable grid penalty.
_PENALTY_CHUNK_ELEMENT_BUDGET = 1 << 20
# Bound the boolean plane materialized by finiteness checks.
_FINITE_CHECK_ELEMENT_BUDGET = 1 << 20


def _clip_ratios() -> Tuple[float, ...]:
    """Return the paper's clipping ratio grid ``0.35, 0.40, ..., 1.00``."""

    return tuple(0.35 + index * 0.05 for index in range(14))


def recast_clip_ratios(
    clip_min: float = 0.35,
    clip_max: float = 1.0,
    clip_step: float = 0.05,
) -> Tuple[float, ...]:
    """Build the deterministic ascending clipping-ratio candidate grid."""

    for name, value in (
        ("clip_min", clip_min),
        ("clip_max", clip_max),
        ("clip_step", clip_step),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite positive number.")
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be a finite positive number.")
    if float(clip_min) > float(clip_max):
        raise ValueError("clip_min must not exceed clip_max.")
    count = int(math.floor((float(clip_max) - float(clip_min)) / float(clip_step) + 1e-9)) + 1
    return tuple(float(clip_min) + index * float(clip_step) for index in range(count))


def _validate_mode_and_bits(mode: Any, bits: Any) -> Tuple[str, int]:
    if not isinstance(mode, str) or mode not in RECAST_MODES:
        raise ValueError(
            f"ReCast mode must be one of {RECAST_MODES}, got {mode!r}."
        )
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise ValueError(
            f"ReCast bits must be one of {RECAST_SUPPORTED_BITS}, got {bits!r}."
        )
    if bits not in RECAST_SUPPORTED_BITS:
        raise ValueError(
            f"ReCast bits must be one of {RECAST_SUPPORTED_BITS}, got {bits!r}."
        )
    if mode == "ternary" and bits != 2:
        raise ValueError(
            f"ReCast ternary mode requires bits=2, got bits={bits}."
        )
    return mode, bits


def _validate_group_size(group_size: Any) -> None:
    if group_size is None:
        return
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(
            f"ReCast group_size must be None, -1, or a positive integer, got {group_size!r}."
        )
    if group_size == 0 or group_size < -1:
        raise ValueError(
            f"ReCast group_size must be None, -1, or a positive integer, got {group_size!r}."
        )


def _effective_group_size(columns: int, group_size: Any) -> int:
    _validate_group_size(group_size)
    if group_size is None or group_size <= 0:
        return int(columns)
    return int(group_size)


def _resolve_work_dtype(
    explicit: Optional[torch.dtype],
    *tensors: torch.Tensor,
) -> torch.dtype:
    if explicit is not None:
        if explicit not in (torch.float32, torch.float64):
            raise ValueError(
                f"ReCast work dtype must be float32 or float64, got {explicit!r}."
            )
        return explicit
    promoted = torch.float32
    for tensor in tensors:
        if tensor is None:
            continue
        if not tensor.is_floating_point():
            raise ValueError(
                f"ReCast expects floating tensors, got dtype {tensor.dtype}."
            )
        promoted = torch.promote_types(promoted, tensor.dtype)
    if promoted not in (torch.float32, torch.float64):
        promoted = torch.float32
    return promoted


def _require_tensor(tensor: Any, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor.")
    return tensor


def _require_finite(tensor: torch.Tensor, name: str) -> None:
    if tensor.numel() <= _FINITE_CHECK_ELEMENT_BUDGET:
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} contains non-finite values.")
        return
    rows = tensor.shape[0] if tensor.ndim else 1
    row_elements = max(1, tensor.numel() // max(1, rows))
    row_chunk = max(1, _FINITE_CHECK_ELEMENT_BUDGET // row_elements)
    for start in range(0, rows, row_chunk):
        chunk = tensor[start : start + row_chunk]
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError(f"{name} contains non-finite values.")


def _require_2d(tensor: torch.Tensor, name: str) -> Tuple[int, int]:
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional tensor.")
    rows, columns = int(tensor.shape[0]), int(tensor.shape[1])
    if rows <= 0 or columns <= 0:
        raise ValueError(f"{name} must be non-empty.")
    return rows, columns


def _dead_columns_from_energy(energy: torch.Tensor) -> torch.Tensor:
    """Return calibration-dead input columns for one input-energy vector.

    An all-dead vector means the layer received no usable calibration signal;
    leave its columns live so the existing weight-range fallback still runs.
    """

    dead = (energy <= 0) | ~torch.isfinite(energy)
    if bool(dead.all()):
        return torch.zeros_like(dead)
    return dead


def _mode_bounds(mode: str, bits: int) -> Tuple[int, int]:
    """Return ``(max_code, fixed_zero)`` for one ReCast format."""

    if mode == "ternary":
        return 2, 1
    max_code = (1 << bits) - 1
    fixed_zero = 1 << (bits - 1) if mode == "signed" else 0
    return max_code, fixed_zero


def _expand_group_values(
    values: torch.Tensor,
    columns: int,
    group_size: Any,
) -> torch.Tensor:
    """Broadcast ``[rows, groups]`` values to ``[rows, columns]``."""

    step = _effective_group_size(columns, group_size)
    group_of_column = torch.arange(
        columns, dtype=torch.int64, device=values.device
    ) // step
    return values[:, group_of_column]


@dataclass
class ReCastGrid:
    """Per-group grid fitted by :func:`initialize_recast_grid`."""

    scales: torch.Tensor
    zeros: torch.Tensor
    codes: torch.Tensor
    bits: int
    group_size: int
    mode: str


@dataclass
class ReCastQuantResult:
    """Packed payload produced by :func:`finalize_recast_quantization`."""

    codes: torch.Tensor
    scales: torch.Tensor
    zeros: Optional[torch.Tensor]
    quantized_weight: torch.Tensor
    in_features: int
    out_features: int
    bits: int
    group_size: int
    mode: str
    stats: Dict[str, Any] = field(default_factory=dict)


def initialize_recast_grid(
    weight: torch.Tensor,
    h: torch.Tensor,
    *,
    bits: int = 2,
    group_size: Any = -1,
    mode: str = "signed",
    clip_ratios: Optional[Sequence[float]] = None,
    work_dtype: Optional[torch.dtype] = None,
) -> ReCastGrid:
    """Initialize one affine grid per output row and input group (Eq. 12-13).

    ``h`` is the per-input-channel second moment ``sum_t x_tj**2 / T``.
    Candidates are evaluated in deterministic z-major order and, within each
    zero point, ascending clipping-ratio order.  Ties keep the earlier
    candidate because updates require a strict improvement.
    """

    mode, bits = _validate_mode_and_bits(mode, bits)
    _validate_group_size(group_size)
    weight = _require_tensor(weight, "weight")
    h = _require_tensor(h, "h")
    rows, columns = _require_2d(weight, "weight")
    if h.ndim != 1 or h.shape[0] != columns:
        raise ValueError(
            f"h must have shape ({columns},), got {tuple(h.shape)}."
        )
    _require_finite(weight, "weight")
    _require_finite(h, "h")

    work = _resolve_work_dtype(work_dtype, weight, h)
    device = weight.device
    work_weight = weight.to(device=device, dtype=work)
    work_h = h.to(device=device, dtype=work)
    dead = _dead_columns_from_energy(work_h)
    if bool(dead.any()):
        work_weight = work_weight.clone()
        work_weight.masked_fill_(dead.unsqueeze(0), 0.0)
    step = _effective_group_size(columns, group_size)
    groups = codec.recast_group_count(columns, group_size)
    max_code, fixed_zero = _mode_bounds(mode, bits)
    if mode == "signed":
        z0 = 1 << (bits - 1)
        zero_candidates = [float(z0), float(z0 - 1)]
        fallback_zero = float(z0)
    elif mode == "ternary":
        zero_candidates = [1.0]
        fallback_zero = 1.0
    else:
        zero_candidates = [index / 2.0 for index in range(2 * max_code + 1)]
        fallback_zero = 0.0
    ratios = tuple(clip_ratios) if clip_ratios is not None else _clip_ratios()
    if not ratios:
        raise ValueError("clip_ratios must not be empty.")

    scales_out = torch.ones((rows, groups), dtype=work, device=device)
    zeros_out = torch.full((rows, groups), fallback_zero, dtype=work, device=device)
    codes_out = torch.zeros((rows, columns), dtype=torch.int64, device=device)
    differentiable = torch.is_grad_enabled() and (
        weight.requires_grad or h.requires_grad
    )

    for group in range(groups):
        start = group * step
        stop = min(start + step, columns)
        group_weight = work_weight[:, start:stop]
        group_h = work_h[start:stop]
        width = stop - start

        all_zero = group_weight.abs().amax(dim=1) == 0
        low = (-group_weight.amin(dim=1)).clamp_min(0)
        high = group_weight.amax(dim=1).clamp_min(0)

        best_error = torch.full(
            (rows,), float("inf"), dtype=work, device=device
        )
        best_scale = torch.ones((rows,), dtype=work, device=device)
        best_zero = torch.full(
            (rows,), fallback_zero, dtype=work, device=device
        )
        if differentiable:
            best_codes = torch.full(
                (rows, width), int(fallback_zero), dtype=torch.int64, device=device
            )
        else:
            best_codes = torch.full(
                (rows, width), fallback_zero, dtype=work, device=device
            )
            codes_buf = torch.empty((rows, width), dtype=work, device=device)
            decoded_buf = torch.empty_like(codes_buf)
            error_buf = torch.empty_like(codes_buf)

        for zero in zero_candidates:
            terms = []
            if zero > 0.0:
                terms.append(low / zero)
            if max_code - zero > 0.0:
                terms.append(high / (max_code - zero))
            if not terms:
                continue
            bound = terms[0] if len(terms) == 1 else torch.maximum(terms[0], terms[1])
            for ratio in ratios:
                scale = float(ratio) * bound
                valid = (
                    torch.isfinite(scale)
                    & (scale > 0)
                    & (~all_zero)
                )
                scale = scale.clamp(min=RECAST_MIN_SCALE, max=RECAST_MAX_SCALE)
                safe_scale = torch.where(valid, scale, torch.ones_like(scale))
                if differentiable:
                    quotient = group_weight / safe_scale.unsqueeze(1) + zero
                    candidate_codes = torch.round(quotient).clamp(0, max_code).to(
                        torch.int64
                    )
                    decoded = safe_scale.unsqueeze(1) * (
                        candidate_codes.to(work) - zero
                    )
                    error = (
                        (group_weight - decoded).square() * group_h.unsqueeze(0)
                    ).sum(dim=1)
                else:
                    torch.div(
                        group_weight, safe_scale.unsqueeze(1), out=codes_buf
                    )
                    codes_buf.add_(zero)
                    codes_buf.round_().clamp_(0, max_code)
                    torch.sub(codes_buf, zero, out=decoded_buf)
                    decoded_buf.mul_(safe_scale.unsqueeze(1))
                    torch.sub(group_weight, decoded_buf, out=error_buf)
                    error_buf.square_()
                    error_buf.mul_(group_h.unsqueeze(0))
                    error = error_buf.sum(dim=1)
                    candidate_codes = codes_buf
                error = torch.where(valid, error, torch.full_like(error, float("inf")))
                update = valid & (error < best_error)
                if bool(update.any()):
                    best_error = torch.where(update, error, best_error)
                    best_scale = torch.where(update, scale, best_scale)
                    best_zero = torch.where(
                        update, torch.full_like(scale, zero), best_zero
                    )
                    if differentiable:
                        best_codes = torch.where(
                            update.unsqueeze(1), candidate_codes, best_codes
                        )
                    else:
                        torch.where(
                            update.unsqueeze(1),
                            candidate_codes,
                            best_codes,
                            out=best_codes,
                        )

        if bool(all_zero.any()):
            fallback_code = int(fallback_zero)
            best_scale = torch.where(all_zero, torch.ones_like(best_scale), best_scale)
            best_zero = torch.where(
                all_zero, torch.full_like(best_zero, fallback_zero), best_zero
            )
            if differentiable:
                best_codes = torch.where(
                    all_zero.unsqueeze(1),
                    torch.full_like(best_codes, fallback_code),
                    best_codes,
                )
            else:
                torch.where(
                    all_zero.unsqueeze(1),
                    torch.full_like(best_codes, fallback_zero),
                    best_codes,
                    out=best_codes,
                )

        scales_out[:, group] = best_scale
        zeros_out[:, group] = best_zero
        codes_out[:, start:stop] = (
            best_codes if differentiable else best_codes.to(torch.int64)
        )

    return ReCastGrid(
        scales=scales_out,
        zeros=zeros_out,
        codes=codes_out,
        bits=bits,
        group_size=-1 if group_size is None else int(group_size),
        mode=mode,
    )


class _ReCastGridPenalty(torch.autograd.Function):
    """Chunked grid penalty with analytic gradients.

    The chunked path never materializes the expanded ``scales``/``zeros``
    matrices or retains a full-plane autograd graph.  Its arithmetic matches
    the full-plane formula; only FP32 scalar sum order can differ across
    row-chunk boundaries.
    """

    @staticmethod
    def forward(ctx, w, s, z, energy, bits, group_size, mode):
        rows, columns = w.shape
        groups = s.shape[1]
        step = _effective_group_size(columns, group_size)
        group_of_column = (
            torch.arange(columns, dtype=torch.int64, device=w.device) // step
        )
        max_code, fixed_zero = _mode_bounds(mode, bits)
        row_chunk = max(1, _PENALTY_CHUNK_ELEMENT_BUDGET // max(1, columns))
        numerator = None
        denominator = None
        for start in range(0, rows, row_chunk):
            stop = min(rows, start + row_chunk)
            w_chunk = w[start:stop]
            s_chunk = s[start:stop]
            s_broadcast = s_chunk[:, group_of_column]
            if z is None:
                z_broadcast = torch.full_like(s_broadcast, float(fixed_zero))
            else:
                z_broadcast = z[start:stop][:, group_of_column]
            v = w_chunk / s_broadcast + z_broadcast
            v_bar = v.clamp(min=0.0, max=float(max_code))
            e = (
                s_broadcast / math.pi * torch.sin(math.pi * v_bar)
                + s_broadcast * (v - v_bar)
            )
            chunk_numerator = (energy.unsqueeze(0) * e.square()).sum()
            chunk_denominator = (
                energy.unsqueeze(0) * w_chunk.square()
            ).sum()
            if numerator is None:
                numerator = chunk_numerator
                denominator = chunk_denominator
            else:
                numerator = numerator + chunk_numerator
                denominator = denominator + chunk_denominator
        ctx.save_for_backward(w, s, z, energy)
        ctx.bits = bits
        ctx.group_size = group_size
        ctx.mode = mode
        ctx.groups = groups
        ctx.max_code = max_code
        ctx.fixed_zero = float(fixed_zero)
        ctx.numerator = numerator.detach()
        ctx.denominator = denominator.detach()
        return numerator / denominator, denominator

    @staticmethod
    def backward(ctx, grad_penalty, grad_denominator):
        del grad_denominator
        w, s, z, energy = ctx.saved_tensors
        rows, columns = w.shape
        groups = ctx.groups
        step = _effective_group_size(columns, ctx.group_size)
        group_of_column = (
            torch.arange(columns, dtype=torch.int64, device=w.device) // step
        )
        max_code = float(ctx.max_code)
        fixed_zero = ctx.fixed_zero
        numerator = ctx.numerator
        denominator = ctx.denominator
        ratio = numerator / denominator
        scale_grad = grad_penalty / denominator
        grad_w = torch.empty_like(w) if ctx.needs_input_grad[0] else None
        grad_s = (
            torch.zeros_like(s) if ctx.needs_input_grad[1] else None
        )
        grad_z = (
            torch.zeros_like(z)
            if z is not None and ctx.needs_input_grad[2]
            else None
        )
        grad_energy = (
            torch.zeros_like(energy) if ctx.needs_input_grad[3] else None
        )
        row_chunk = max(1, _PENALTY_CHUNK_ELEMENT_BUDGET // max(1, columns))
        for start in range(0, rows, row_chunk):
            stop = min(rows, start + row_chunk)
            w_chunk = w[start:stop]
            s_chunk = s[start:stop]
            s_broadcast = s_chunk[:, group_of_column]
            if z is None:
                z_broadcast = torch.full_like(
                    s_broadcast, float(fixed_zero)
                )
            else:
                z_broadcast = z[start:stop][:, group_of_column]
            v = w_chunk / s_broadcast + z_broadcast
            v_bar = v.clamp(min=0.0, max=max_code)
            sin_term = torch.sin(math.pi * v_bar)
            delta = v - v_bar
            e = s_broadcast / math.pi * sin_term + s_broadcast * delta
            inside = (v > 0.0) & (v < max_code)
            cos_term = torch.cos(math.pi * v_bar)
            de_dv = s_broadcast * torch.where(
                inside, cos_term, torch.ones_like(v_bar)
            )
            weight_energy = energy.unsqueeze(0)
            if grad_w is not None:
                gw = (
                    weight_energy
                    * e
                    * (de_dv / s_broadcast)
                    - ratio * weight_energy * w_chunk
                ) * (2.0 * scale_grad)
                grad_w[start:stop] = gw
                del gw
            if grad_s is not None or grad_z is not None:
                factor = (2.0 * scale_grad) * weight_energy * e
                if grad_z is not None:
                    dz = factor * de_dv
                    _accumulate_group_grad(
                        grad_z, start, stop, groups, columns, step,
                        group_of_column, dz,
                    )
                    del dz
                if grad_s is not None:
                    ds = factor * (
                        de_dv * (-w_chunk / (s_broadcast * s_broadcast))
                        + sin_term / math.pi
                        + delta
                    )
                    _accumulate_group_grad(
                        grad_s, start, stop, groups, columns, step,
                        group_of_column, ds,
                    )
                    del ds
                del factor
            if grad_energy is not None:
                ge = (
                    (e.square() - ratio * w_chunk.square()).sum(dim=0)
                ) * scale_grad
                grad_energy.add_(ge)
                del ge
            del (
                w_chunk, s_chunk, s_broadcast, z_broadcast, v, v_bar,
                sin_term, delta, e, inside, cos_term, de_dv, weight_energy,
            )
        return (
            grad_w,
            grad_s,
            grad_z,
            grad_energy,
            None,
            None,
            None,
        )


def _accumulate_group_grad(
    target: torch.Tensor,
    start: int,
    stop: int,
    groups: int,
    columns: int,
    step: int,
    group_of_column: torch.Tensor,
    values: torch.Tensor,
) -> None:
    chunk_rows = stop - start
    if columns % step == 0:
        view = values.view(chunk_rows, groups, step)
        target[start:stop].add_(view.sum(dim=2))
        return
    target[start:stop].index_add_(
        1,
        group_of_column,
        values,
    )


def recast_grid_penalty(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    h: torch.Tensor,
    *,
    bits: int = 2,
    group_size: Any = -1,
    mode: str = "signed",
) -> Optional[torch.Tensor]:
    """Return Eq. (7) grid-attraction penalty for one layer, or ``None``.

    ``None`` marks a layer whose weighted weight energy is zero, matching the
    specification's undefined-penalty skip.  The returned scalar preserves
    autograd through ``weight``, ``scales`` and asymmetric ``zeros``; the
    denominator is differentiated as well.
    """

    mode, bits = _validate_mode_and_bits(mode, bits)
    _validate_group_size(group_size)
    weight = _require_tensor(weight, "weight")
    scales = _require_tensor(scales, "scales")
    h = _require_tensor(h, "h")
    rows, columns = _require_2d(weight, "weight")
    groups = codec.recast_group_count(columns, group_size)
    if tuple(scales.shape) != (rows, groups):
        raise ValueError(
            "scales must have shape "
            f"{(rows, groups)}, got {tuple(scales.shape)}."
        )
    if zeros is not None:
        zeros = _require_tensor(zeros, "zeros")
        if tuple(zeros.shape) != (rows, groups):
            raise ValueError(
                "zeros must have shape "
                f"{(rows, groups)}, got {tuple(zeros.shape)}."
            )
    if h.ndim != 1 or h.shape[0] != columns:
        raise ValueError(
            "h must have shape "
            f"({columns},), got {tuple(h.shape)}."
        )
    if mode == "asymmetric" and zeros is None:
        raise ValueError("ReCast asymmetric penalty requires zeros.")
    _require_finite(weight, "weight")
    _require_finite(scales, "scales")
    _require_finite(h, "h")
    if zeros is not None:
        _require_finite(zeros, "zeros")

    work = _resolve_work_dtype(None, weight, scales, zeros, h)
    device = weight.device
    s = scales.to(device=device, dtype=work)
    z = None if zeros is None else zeros.to(device=device, dtype=work)
    energy = h.to(device=device, dtype=work)
    max_code, fixed_zero = _mode_bounds(mode, bits)

    step = _effective_group_size(columns, group_size)
    group_of_column = torch.arange(
        columns, dtype=torch.int64, device=device
    ) // step
    if bool((s == 0).any()):
        raise ValueError("ReCast grid penalty requires non-zero scales.")
    if mode in ("asymmetric", "ternary") and bool((s <= 0).any()):
        raise ValueError(
            "ReCast asymmetric and ternary grid penalties require positive scales."
        )

    if rows * columns <= _PENALTY_CHUNK_ELEMENT_BUDGET:
        w = weight.to(device=device, dtype=work)
        s_broadcast = s[:, group_of_column]
        if z is None:
            z_broadcast = torch.full_like(s_broadcast, float(fixed_zero))
        else:
            z_broadcast = z[:, group_of_column]
        v = w / s_broadcast + z_broadcast
        v_bar = v.clamp(min=0.0, max=float(max_code))
        e = (
            s_broadcast / math.pi * torch.sin(math.pi * v_bar)
            + s_broadcast * (v - v_bar)
        )
        numerator = (energy.unsqueeze(0) * e.square()).sum()
        denominator = (energy.unsqueeze(0) * w.square()).sum()
        den_value = float(denominator.detach())
        if not math.isfinite(den_value) or den_value <= 0.0:
            return None
        return numerator / denominator

    w = weight.to(device=device, dtype=work)
    penalty, denominator = _ReCastGridPenalty.apply(
        w, s, z, energy, bits, group_size, mode
    )
    den_value = float(denominator.detach())
    if not math.isfinite(den_value) or den_value <= 0.0:
        return None
    return penalty


def recast_token_loss(
    produced: torch.Tensor,
    target: torch.Tensor,
    keep_mask: Optional[torch.Tensor] = None,
    token_floor: float = 1e-8,
    *,
    keep_accumulation_dtype: bool = False,
) -> torch.Tensor:
    """Return the squared, token-balanced reconstruction loss (Eq. 4).

    ``produced`` and ``target`` have shape ``[..., hidden]``.  ``keep_mask``
    optionally selects valid tokens over the leading dimensions.  Invalid
    tokens contribute no loss and receive zero gradient. Set
    ``keep_accumulation_dtype`` when combining batches whose individual
    losses may exceed the working dtype before averaging.
    """

    produced = _require_tensor(produced, "produced")
    target = _require_tensor(target, "target")
    if produced.shape != target.shape:
        raise ValueError(
            "produced and target must have the same shape, got "
            f"{tuple(produced.shape)} and {tuple(target.shape)}."
        )
    if produced.ndim < 1 or produced.shape[-1] <= 0:
        raise ValueError("produced and target must have a non-empty hidden axis.")
    if isinstance(token_floor, bool) or not isinstance(token_floor, (int, float)):
        raise ValueError("token_floor must be a positive finite number.")
    if not math.isfinite(float(token_floor)) or float(token_floor) <= 0.0:
        raise ValueError("token_floor must be a positive finite number.")

    work = _resolve_work_dtype(None, produced, target)
    device = produced.device
    floor_root = math.sqrt(float(token_floor))
    accumulation_dtype = work
    if work == torch.float32 and produced.numel() and device.type in ("cpu", "cuda"):
        peak = float(produced.detach().abs().amax())
        if not math.isfinite(peak):
            raise ValueError("produced contains non-finite values.")
        limits = torch.finfo(work)
        # The row scale is at least half the floor root and the normalized
        # target magnitude is below two. Bound the squared residual sum over
        # all tokens, leaving headroom for the target-norm gradient as well.
        safe_peak = floor_root * math.sqrt(limits.max / (64 * produced.numel()))
        if peak > safe_peak or not limits.tiny <= token_floor <= limits.max:
            accumulation_dtype = torch.float64
    else:
        _require_finite(produced, "produced")
    _require_finite(target, "target")

    hidden = produced.shape[-1]
    leading = produced.shape[:-1]
    prod_rows = produced.reshape(-1, hidden)
    targ_rows = target.reshape(-1, hidden).to(device=device)

    if keep_mask is not None:
        keep_mask = _require_tensor(keep_mask, "keep_mask")
        if tuple(keep_mask.shape) != tuple(leading):
            raise ValueError(
                "keep_mask must match the leading dimensions "
                f"{tuple(leading)}, got {tuple(keep_mask.shape)}."
            )
        keep_mask = keep_mask.to(device=device)
        valid = keep_mask.reshape(-1).bool()
        if not bool(valid.any()):
            raise ValueError("recast_token_loss has no valid tokens.")
        prod_rows = prod_rows[valid]
        targ_rows = targ_rows[valid]

    prod_rows = prod_rows.to(dtype=accumulation_dtype)
    targ_rows = targ_rows.to(dtype=accumulation_dtype)
    # Normalize both operands before subtracting or squaring. A detached
    # power-of-two scale cancels from Eq. 4 and preserves the relative loss
    # and its gradients even when the unscaled squares overflow.
    magnitude = targ_rows.detach().abs().amax(dim=-1, keepdim=True).clamp_min(floor_root)
    _, exponent = torch.frexp(magnitude)
    # ``torch.ldexp`` launches on the *current* CUDA device (#5263) and stays
    # bit-exact across full FP64 exponents where CUDA ``pow(2.0, e)`` can differ
    # by 1 ULP. Imported locally to avoid a new top-level edge into qlinear.
    from ..nn_modules.qlinear._numerics import tensor_device_context

    with tensor_device_context(magnitude):
        scale = torch.ldexp(torch.ones_like(magnitude), exponent - 1)
    normalized_target = targ_rows / scale
    diff = prod_rows / scale - normalized_target
    numerator = diff.square().sum(dim=-1)
    denominator = normalized_target.square().sum(dim=-1)
    normalized_floor = (floor_root / scale[:, 0]).square()
    loss = (numerator / torch.maximum(denominator, normalized_floor)).mean()
    return loss if keep_accumulation_dtype else loss.to(dtype=work)


def _encode_fixed_grid(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    *,
    bits: int,
    group_size: Any,
    mode: str,
) -> torch.Tensor:
    codes = codec.encode_recast_codes(
        weight,
        scales,
        zeros,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )
    if not isinstance(codes, torch.Tensor):
        raise TypeError("recast_codec.encode_recast_codes must return a Tensor.")
    return codes.to(dtype=torch.int64)


def fixed_grid_gptq(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    *,
    bits: int = 2,
    group_size: Any = -1,
    mode: str = "signed",
    damping: float = 0.01,
    work_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """GPTQ column update with the grid held fixed.

    ``hessian`` is the calibration Gram ``X^T X`` (the caller may normalize
    by token count; the update and its proportional damping are invariant to
    that scale).  Damping is ``damping * mean(diag(H))`` as specified for
    ReCast.  A zero or non-positive mean diagonal falls back to RTN codes.
    """

    mode, bits = _validate_mode_and_bits(mode, bits)
    _validate_group_size(group_size)
    weight = _require_tensor(weight, "weight")
    hessian = _require_tensor(hessian, "hessian")
    scales = _require_tensor(scales, "scales")
    rows, columns = _require_2d(weight, "weight")
    if tuple(hessian.shape) != (columns, columns):
        raise ValueError(
            "hessian must have shape "
            f"{(columns, columns)}, got {tuple(hessian.shape)}."
        )
    groups = codec.recast_group_count(columns, group_size)
    if tuple(scales.shape) != (rows, groups):
        raise ValueError(
            "scales must have shape "
            f"{(rows, groups)}, got {tuple(scales.shape)}."
        )
    if zeros is not None:
        zeros = _require_tensor(zeros, "zeros")
        if tuple(zeros.shape) != (rows, groups):
            raise ValueError(
                "zeros must have shape "
                f"{(rows, groups)}, got {tuple(zeros.shape)}."
            )
    if mode == "asymmetric" and zeros is None:
        raise ValueError("ReCast asymmetric GPTQ requires zeros.")
    _require_finite(weight, "weight")
    _require_finite(hessian, "hessian")
    _require_finite(scales, "scales")
    if zeros is not None:
        _require_finite(zeros, "zeros")
    if isinstance(damping, bool) or not isinstance(damping, (int, float)):
        raise ValueError("damping must be a finite non-negative number.")
    damping = float(damping)
    if not math.isfinite(damping) or damping < 0.0:
        raise ValueError("damping must be a finite non-negative number.")

    work = _resolve_work_dtype(work_dtype, weight, hessian, scales, zeros)
    device = weight.device
    w_work = weight.detach().to(device=device, dtype=work).clone()
    h_work = hessian.detach().to(device=device, dtype=work).clone()
    s_work = scales.detach().to(device=device, dtype=work).clone()
    z_work = (
        None
        if zeros is None
        else zeros.detach().to(device, dtype=work).clone()
    )
    owned_work = [w_work, h_work]
    del w_work, h_work
    return _fixed_grid_gptq_work(
        owned_work,
        s_work,
        z_work,
        rows=rows,
        columns=columns,
        bits=bits,
        group_size=group_size,
        mode=mode,
        damping=damping,
        work=work,
    )


def _fixed_grid_gptq_work(
    owned_work: List[torch.Tensor],
    s_work: torch.Tensor,
    z_work: Optional[torch.Tensor],
    *,
    rows: int,
    columns: int,
    bits: int,
    group_size: Any,
    mode: str,
    damping: float,
    work: torch.dtype,
) -> torch.Tensor:
    """Fixed-grid GPTQ over caller-owned work tensors.

    ``owned_work`` carries the caller's last references to ``[w_work, h_work]``
    so the helper can release each mutable work plane at its last use.
    ``s_work`` and ``z_work`` are read-only.
    """

    w_work, h_work = owned_work
    owned_work.clear()
    device = w_work.device
    max_code, fixed_zero = _mode_bounds(mode, bits)
    step = _effective_group_size(columns, group_size)

    mean_diag = torch.diagonal(h_work).mean()
    if not bool(torch.isfinite(mean_diag)) or float(mean_diag) <= 0.0:
        return _encode_fixed_grid(
            w_work, s_work, z_work, bits=bits, group_size=group_size, mode=mode
        )

    try:
        with quant_blas_backend(device):
            h_work.diagonal().add_(damping * mean_diag)
            h_inv = torch.linalg.inv(h_work)
            del h_work
            factor = cholesky_upper(h_inv)
            del h_inv
        if not bool(torch.isfinite(factor).all()):
            raise torch._C._LinAlgError("non-finite inverse Cholesky factor")
        if bool((torch.diagonal(factor) <= 0).any()):
            raise torch._C._LinAlgError("non-positive inverse Cholesky diagonal")
    except torch.linalg.LinAlgError:
        return _encode_fixed_grid(
            w_work, s_work, z_work, bits=bits, group_size=group_size, mode=mode
        )

    codes = torch.empty((rows, columns), dtype=torch.int64, device=device)
    # Use the regular GPTQ block update with fixed grids. Each column updates
    # only the rest of its block, then one in-place GEMM propagates the error.
    with tf32_high_precision_guard(), quant_blas_backend(device):
        for start in range(0, columns, _GPTQ_BLOCK_SIZE):
            end = min(start + _GPTQ_BLOCK_SIZE, columns)
            errors = torch.empty_like(w_work[:, start:end])
            for column in range(start, end):
                group = column // step
                scale = s_work[:, group]
                zero = float(fixed_zero) if z_work is None else z_work[:, group]
                current = w_work[:, column]
                code = torch.round(current / scale + zero).clamp_(0, max_code).to(torch.int64)
                codes[:, column] = code
                decoded = scale * (code.to(work) - zero)
                delta = (current - decoded) / factor[column, column]
                errors[:, column - start] = delta
                if column + 1 < end:
                    w_work[:, column + 1:end].sub_(
                        delta.unsqueeze(1) * factor[column, column + 1:end].unsqueeze(0)
                    )
            if end < columns:
                _propagate_block_error(w_work[:, end:], errors, factor[start:end, end:])
    return codes


def _round_grid_for_storage(
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    *,
    bits: int,
    group_size: Any,
    mode: str,
    rows: int,
    columns: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    """Round the grid to FP16 and validate that it is storable.

    Returns ``(scales_fp16, zeros_fp16, scales_eff, zeros_eff)`` where the
    ``_eff`` values are FP16-rounded numbers in their original dtype.
    """

    _require_finite(scales, "scales")
    if zeros is not None:
        _require_finite(zeros, "zeros")
    scales_fp16 = scales.detach().to(device=device, dtype=torch.float16)
    scales_eff = scales_fp16.to(dtype=scales.dtype, device=device)
    if not bool(torch.isfinite(scales_fp16).all()):
        raise ValueError("ReCast FP16 scale overflowed to a non-finite value.")
    if bool((scales_fp16 == 0).any()):
        raise ValueError("ReCast FP16 scale underflowed to zero.")
    if bool((scales_eff <= 0).any()):
        raise ValueError(
            "ReCast canonical grid scales must be strictly positive before storage."
        )

    if mode == "asymmetric":
        if zeros is None:
            raise ValueError("ReCast asymmetric finalization requires zeros.")
        zeros_fp16 = zeros.detach().to(device=device, dtype=torch.float16)
        zeros_eff = zeros_fp16.to(dtype=scales.dtype, device=device)
        if not bool(torch.isfinite(zeros_fp16).all()):
            raise ValueError("ReCast FP16 zero-point overflowed.")
        max_code, _ = _mode_bounds(mode, bits)
        if bool((zeros_eff < 0).any()) or bool((zeros_eff > max_code).any()):
            raise ValueError(
                f"ReCast asymmetric zeros must lie in [0, {max_code}]."
            )
        return scales_fp16, zeros_fp16, scales_eff, zeros_eff

    if mode == "signed":
        z0 = 1 << (bits - 1)
        if zeros is None:
            zeros_fp16 = torch.full(
                (rows, codec.recast_group_count(columns, group_size)),
                float(z0),
                dtype=torch.float16,
                device=device,
            )
        else:
            zeros_fp16 = zeros.detach().to(device=device, dtype=torch.float16)
            if not bool(torch.isfinite(zeros_fp16).all()):
                raise ValueError("ReCast signed zero-point is not finite.")
            zeros_eff = zeros_fp16.to(dtype=scales.dtype, device=device)
            allowed = (float(z0), float(z0 - 1))
            if not bool(((zeros_eff == allowed[0]) | (zeros_eff == allowed[1])).all()):
                raise ValueError(
                    "ReCast signed zeros must be z0 or z0-1 per group."
                )
        zeros_eff = zeros_fp16.to(dtype=scales.dtype, device=device)
        return scales_fp16, zeros_fp16, scales_eff, zeros_eff

    # Ternary uses an implicit zero point of one; tolerate a supplied tensor
    # only when it is exactly that constant.
    if zeros is not None:
        zeros_fp16 = zeros.detach().to(device=zeros.device, dtype=torch.float16)
        zeros_eff = zeros_fp16.to(dtype=scales.dtype, device=device)
        if not bool((zeros_eff == 1.0).all()):
            raise ValueError("ReCast ternary zero point must be 1.")
    return scales_fp16, None, scales_eff, None


def finalize_recast_quantization(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
    *,
    bits: int = 2,
    group_size: Any = -1,
    mode: str = "signed",
    quantizer: str = "rtn",
    hessian: Optional[torch.Tensor] = None,
    damping: float = 0.01,
    work_dtype: Optional[torch.dtype] = None,
    dead_columns: Optional[torch.Tensor] = None,
) -> ReCastQuantResult:
    """Round the grid to FP16, encode codes with the stored grid, and pack."""

    mode, bits = _validate_mode_and_bits(mode, bits)
    _validate_group_size(group_size)
    if quantizer not in ("rtn", "gptq"):
        raise ValueError(
            f"ReCast quantizer must be 'rtn' or 'gptq', got {quantizer!r}."
        )
    weight = _require_tensor(weight, "weight")
    rows, columns = _require_2d(weight, "weight")
    _require_finite(weight, "weight")
    scales = _require_tensor(scales, "scales")
    groups = codec.recast_group_count(columns, group_size)
    if tuple(scales.shape) != (rows, groups):
        raise ValueError(
            "scales must have shape "
            f"{(rows, groups)}, got {tuple(scales.shape)}."
        )
    if zeros is not None:
        zeros = _require_tensor(zeros, "zeros")
        if tuple(zeros.shape) != (rows, groups):
            raise ValueError(
                "zeros must have shape "
                f"{(rows, groups)}, got {tuple(zeros.shape)}."
            )
    if quantizer == "gptq":
        if hessian is None:
            raise ValueError("ReCast GPTQ finalization requires a hessian.")
        hessian = _require_tensor(hessian, "hessian")
        if tuple(hessian.shape) != (columns, columns):
            raise ValueError(
                "hessian must have shape "
                f"{(columns, columns)}, got {tuple(hessian.shape)}."
            )
        _require_finite(hessian, "hessian")

    work = _resolve_work_dtype(
        work_dtype,
        weight,
        scales,
        zeros,
        hessian,
    )
    device = weight.device
    if dead_columns is not None:
        dead = dead_columns.to(device=device, dtype=torch.bool)
        if dead.shape != (columns,):
            raise ValueError(
                f"dead_columns must have shape ({columns},), got {tuple(dead.shape)}."
            )
    else:
        dead = None
        if (
            hessian is not None
            and tuple(hessian.shape) == (columns, columns)
        ):
            dead = _dead_columns_from_energy(hessian.diagonal())
    scales_fp16, zeros_fp16, scales_eff, zeros_eff = _round_grid_for_storage(
        scales,
        zeros,
        bits=bits,
        group_size=group_size,
        mode=mode,
        rows=rows,
        columns=columns,
        device=device,
    )
    scales_work = scales_eff.to(dtype=work, device=device)
    zeros_work = (
        None if zeros_eff is None else zeros_eff.to(dtype=work, device=device)
    )

    if quantizer == "rtn":
        mask_weight = dead is not None and bool(dead.any())
        weight_work = weight.to(device, dtype=work, copy=mask_weight)
        if mask_weight:
            weight_work.masked_fill_(dead.unsqueeze(0), 0.0)
        codes = _encode_fixed_grid(
            weight_work,
            scales_work,
            zeros_work if mode != "ternary" else None,
            bits=bits,
            group_size=group_size,
            mode=mode,
        )
        del weight_work
    else:
        owned_work = [
            weight.detach().to(device=device, dtype=work).clone(),
            hessian.detach().to(device=device, dtype=work).clone(),
        ]
        if dead is not None:
            owned_work[0].masked_fill_(dead.unsqueeze(0), 0.0)
        codes = _fixed_grid_gptq_work(
            owned_work,
            scales_work,
            zeros_work if mode != "ternary" else None,
            rows=rows,
            columns=columns,
            bits=bits,
            group_size=group_size,
            mode=mode,
            damping=damping,
            work=work,
        )
    del scales_work
    if zeros_work is not None:
        del zeros_work

    if mode == "signed":
        step = _effective_group_size(columns, group_size)
        groups = codec.recast_group_count(columns, group_size)
        padded_columns = groups * step
        if padded_columns != columns:
            # ``canonical_to_signed_storage`` infers the group width from the
            # column count.  Pad the trailing partial group with neutral codes
            # so the codec applies the mirror to exactly the real columns.
            mirror_codes = torch.zeros(
                (rows, padded_columns),
                dtype=codes.dtype,
                device=codes.device,
            )
            mirror_codes[:, :columns] = codes
            del codes
        else:
            mirror_codes = codes
            del codes
        stored_codes, stored_scales = codec.canonical_to_signed_storage(
            mirror_codes,
            scales_fp16,
            zeros_fp16,
            bits=bits,
        )
        del mirror_codes
        stored_codes = stored_codes[:, :columns]
        stored_scales = stored_scales.to(dtype=torch.float16)
        packed = codec.pack_recast_codes(
            stored_codes.to(dtype=torch.int64), bits=bits, mode="signed"
        )
        del stored_codes
        zeros_out = None
    else:
        packed = codec.pack_recast_codes(
            codes.to(dtype=torch.int64), bits=bits, mode=mode
        )
        del codes
        stored_scales = scales_fp16
        zeros_out = zeros_fp16 if mode == "asymmetric" else None

    decoded = codec.decode_recast_weight(
        packed,
        stored_scales,
        zeros_out,
        in_features=columns,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=torch.float32,
        out_features=rows,
    )
    stats = {
        "quantizer": quantizer,
        "damping": float(damping) if quantizer == "gptq" else None,
    }
    return ReCastQuantResult(
        codes=packed,
        scales=stored_scales,
        zeros=zeros_out,
        quantized_weight=decoded,
        in_features=columns,
        out_features=rows,
        bits=bits,
        group_size=-1 if group_size is None else int(group_size),
        mode=mode,
        stats=stats,
    )


class ReCastPrefixLinear(nn.Module):
    """Differentiable prefix-rescaling view of one packed ReCast linear.

    The integer codes are fixed buffers.  ``scales`` and, for asymmetric
    grids, ``zeros`` are trainable FP32 parameters.  ``forward`` decodes the
    weight per call and never retains a dense decoded weight.
    """

    def __init__(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        zeros: Optional[torch.Tensor] = None,
        *,
        in_features: int,
        out_features: int,
        bits: int,
        group_size: Any = -1,
        mode: str = "signed",
        bias: Optional[torch.Tensor] = None,
        work_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        mode, bits = _validate_mode_and_bits(mode, bits)
        _validate_group_size(group_size)
        if not isinstance(codes, torch.Tensor):
            raise ValueError("codes must be a torch.Tensor.")
        if codes.ndim != 2 or codes.dtype != torch.uint8:
            raise ValueError("codes must be a two-dimensional uint8 tensor.")
        expected_bytes = codec.recast_packed_bytes(in_features, bits, mode)
        if tuple(codes.shape) != (out_features, expected_bytes):
            raise ValueError(
                f"codes must have shape {(out_features, expected_bytes)}, "
                f"got {tuple(codes.shape)}."
            )
        if work_dtype not in (torch.float32, torch.float64):
            raise ValueError("work_dtype must be float32 or float64.")
        groups = codec.recast_group_count(in_features, group_size)
        if not isinstance(scales, torch.Tensor) or tuple(scales.shape) != (
            out_features,
            groups,
        ):
            raise ValueError(
                f"scales must have shape {(out_features, groups)}."
            )
        if mode == "asymmetric" and zeros is None:
            raise ValueError("asymmetric prefix linear requires zeros.")
        if zeros is not None and tuple(zeros.shape) != (out_features, groups):
            raise ValueError(
                f"zeros must have shape {(out_features, groups)}."
            )

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = int(bits)
        self.group_size = -1 if group_size is None else int(group_size)
        self.mode = mode
        self.work_dtype = work_dtype
        self.register_buffer("codes", codes.detach().clone(), persistent=False)
        self.scales = nn.Parameter(
            scales.detach().to(dtype=torch.float32).clone(),
            requires_grad=True,
        )
        if zeros is not None:
            self.zeros = nn.Parameter(
                zeros.detach().to(dtype=torch.float32).clone(),
                requires_grad=True,
            )
        else:
            self.register_parameter("zeros", None)
        if bias is not None:
            if bias.shape != (self.out_features,):
                raise ValueError(
                    f"bias must have shape ({self.out_features},)."
                )
            self.register_buffer(
                "bias",
                bias.detach().to(dtype=torch.float32).clone(),
                persistent=False,
            )
        else:
            self.bias = None

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dtype = self.work_dtype if dtype is None else dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("ReCast decode dtype must be float32 or float64.")
        return codec.decode_recast_weight(
            self.codes,
            self.scales,
            self.zeros,
            in_features=self.in_features,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            dtype=dtype,
            out_features=self.out_features,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_dtype = x.dtype
        flat = x.reshape(-1, self.in_features).to(dtype=self.work_dtype)
        bias = None if self.bias is None else self.bias.to(dtype=self.work_dtype)

        def _linear(flat_arg, scales_arg, zeros_arg):
            weight = codec.decode_recast_weight(
                self.codes,
                scales_arg,
                zeros_arg,
                in_features=self.in_features,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
                dtype=self.work_dtype,
                out_features=self.out_features,
            )
            return F.linear(flat_arg, weight, bias)

        # Prefix replay only needs the decoded weight for the current step.
        # Recomputing the tile in backward bounds retained FP32 weight planes
        # to one prefix projection instead of the whole window.
        if torch.is_grad_enabled() and (
            self.scales.requires_grad
            or (self.zeros is not None and self.zeros.requires_grad)
            or flat.requires_grad
        ):
            output = checkpoint.checkpoint(
                _linear,
                flat,
                self.scales,
                self.zeros,
                use_reentrant=False,
            )
        else:
            output = _linear(flat, self.scales, self.zeros)
        return output.reshape(*x.shape[:-1], self.out_features).to(
            dtype=original_dtype
        )

    def clear_weight_cache(self) -> None:
        """The prefix view never retains a decoded weight."""

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, mode={self.mode}"
        )


class ReCastBlockOptimizer:
    """Small Adam driver for one ReCast block shaping pass.

    The caller owns the differentiable block/prefix forward and passes a
    closure returning the total loss for a given grid-attraction weight.  The
    penalty weight follows the specification's linear schedule
    ``k / (steps - 1)`` for ``steps > 1`` (zero for a single step).
    """

    def __init__(
        self,
        parameters: Iterable[torch.Tensor],
        *,
        steps: int = 1000,
        lr: float = 2e-5,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        max_grad_norm: Optional[float] = None,
    ):
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a non-negative integer.")
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise ValueError("lr must be a positive finite number.")
        if not math.isfinite(float(lr)) or float(lr) <= 0.0:
            raise ValueError("lr must be a positive finite number.")
        if (
            not isinstance(betas, (tuple, list))
            or len(betas) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not (0.0 <= float(value) < 1.0)
                for value in betas
            )
        ):
            raise ValueError("betas must be two numbers in [0, 1).")
        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float))
            or not math.isfinite(float(eps))
            or float(eps) <= 0.0
        ):
            raise ValueError("eps must be a positive finite number.")
        if max_grad_norm is not None:
            if (
                isinstance(max_grad_norm, bool)
                or not isinstance(max_grad_norm, (int, float))
                or not math.isfinite(float(max_grad_norm))
                or float(max_grad_norm) <= 0.0
            ):
                raise ValueError("max_grad_norm must be a positive finite number.")

        params = list(parameters)
        if not params:
            raise ValueError("ReCastBlockOptimizer requires at least one parameter.")
        for parameter in params:
            if not isinstance(parameter, torch.Tensor):
                raise ValueError("ReCastBlockOptimizer parameters must be tensors.")
            if not parameter.is_floating_point():
                raise ValueError("ReCastBlockOptimizer parameters must be floating.")
            if not parameter.requires_grad:
                raise ValueError(
                    "ReCastBlockOptimizer parameters must require gradients."
                )
        self.parameters = params
        self.steps = steps
        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.max_grad_norm = None if max_grad_norm is None else float(max_grad_norm)
        self.optimizer = torch.optim.Adam(
            self.parameters,
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            foreach=False,
        )

    def penalty_weight(self, step_index: int) -> float:
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise ValueError("step_index must be an integer.")
        if step_index < 0 or step_index >= self.steps:
            raise ValueError(
                f"step_index must be in [0, {self.steps}), got {step_index}."
            )
        if self.steps <= 1:
            return 0.0
        return float(step_index) / float(self.steps - 1)

    def step(
        self,
        loss_fn: Callable[[float], torch.Tensor],
        *,
        step_index: int,
        project: Optional[Callable[[int, float], None]] = None,
    ) -> float:
        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable.")
        self.optimizer.zero_grad(set_to_none=True)
        penalty_weight = self.penalty_weight(step_index)
        loss = loss_fn(penalty_weight)
        if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
            raise ValueError("loss_fn must return a scalar torch.Tensor.")
        if not bool(torch.isfinite(loss).all()):
            raise ValueError("ReCast loss is non-finite.")
        loss.backward()
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.parameters, self.max_grad_norm
            )
        self.optimizer.step()
        if project is not None:
            project(step_index, penalty_weight)
        return float(loss.detach())

    def run(
        self,
        loss_fn: Callable[[float], torch.Tensor],
        *,
        project: Optional[Callable[[int, float], None]] = None,
    ) -> List[float]:
        losses = []
        for step_index in range(self.steps):
            losses.append(
                self.step(loss_fn, step_index=step_index, project=project)
            )
        return losses


# Short aliases retained for callers that prefer the mixed-case spelling.
RecastGrid = ReCastGrid
RecastQuantResult = ReCastQuantResult
RecastPrefixLinear = ReCastPrefixLinear
RecastBlockOptimizer = ReCastBlockOptimizer


__all__ = [
    "RECAST_LAYOUT_ID",
    "RECAST_MODES",
    "RECAST_SUPPORTED_BITS",
    "ReCastBlockOptimizer",
    "ReCastGrid",
    "ReCastPrefixLinear",
    "ReCastQuantResult",
    "finalize_recast_quantization",
    "fixed_grid_gptq",
    "initialize_recast_grid",
    "recast_clip_ratios",
    "recast_grid_penalty",
    "recast_token_loss",
]
