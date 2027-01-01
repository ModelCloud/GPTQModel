# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CDQuant (arXiv:2406.17542v3) clean-room Torch implementation.

Each output row is an affine grid ``a * q + b`` with one scale and offset per
input group.  Optimal Weight Clipping (OWC) chooses a clipping strength per
group; OWC-CD greedily refines the group grids against the undamped Hessian;
CD then optimizes one code at a time under the damped objective, and BCD
optimizes random blocks of codes.  The persisted layout is
``cdquant-affine-v1`` (see ``cdquant_codec``).
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import is_conv1d

from ..looper.named_module import NamedModule
from ..utils.fallback import should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from ..utils.quant_metrics import relative_error_from_energies
from .cdquant_codec import (
    CDQUANT_BITS,
    CDQUANT_LAYOUT_VERSION,
    cdquant_group_count,
    decode_cdquant_weight,
    pack_cdquant_codes,
    packed_bytes,
)
from .config import CDQuantConfig
from .device_order import device_reduction_key as _device_reduction_key


log = setup_logger()

CDQUANT_GAMMA_GRID: Tuple[float, ...] = tuple(j / 50.0 for j in range(1, 51))
_HESSIAN_DTYPE = torch.float64
# Upper bound on the candidate-grid residual elements materialized for one row
# chunk during OWC/OWC-CD.
_ROW_CHUNK_ELEMENT_BUDGET = 16_000_000
# Bound on the decoded-weight and projection planes materialized per row chunk.
_DECODE_CHUNK_ELEMENT_BUDGET = 2_000_000
# Bound on each FP64 projection-error row chunk.
_PROJECTION_CHUNK_ELEMENT_BUDGET = 500_000
# Row-chunk budget for the FP64 calibration-energy product in ``quantize_weight``.
_ENERGY_CHUNK_ELEMENT_BUDGET = 1_000_000
# Upper bound on candidate-grid elements materialized for one BCD block batch.
_BCD_CANDIDATE_ELEMENT_BUDGET = 2_000_000
# Upper bound on candidate elements materialized for one OWC/OWC-CD group batch.
_CANDIDATE_BATCH_ELEMENT_BUDGET = 4_000_000


@dataclass
class CDQuantQuantResult:
    """Packed payload produced by :class:`CDQuant`."""

    codes: torch.Tensor
    scales: torch.Tensor
    offsets: torch.Tensor
    quantized_weight: Optional[torch.Tensor]
    in_features: int
    out_features: int
    bits: int
    group_size: int
    stats: Dict[str, Any] = field(default_factory=dict)


def _check_work_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"CDQuant work dtype must be float32 or float64, got {dtype}.")
    return dtype


def _check_scale_dtype(dtype: Optional[torch.dtype]) -> Optional[torch.dtype]:
    if dtype is None or dtype in (torch.float32, torch.float64, torch.float16):
        return dtype
    raise ValueError(
        f"CDQuant scale dtype must be float16/float32/float64 or None, got {dtype}."
    )


def _effective_group(columns: int, group_size: int) -> int:
    if group_size == -1:
        return columns
    if group_size <= 0:
        raise ValueError(f"CDQuant group_size must be -1 or positive, got {group_size}.")
    return min(group_size, columns)


def _group_slices(columns: int, group_size: int) -> List[Tuple[int, int]]:
    size = _effective_group(columns, group_size)
    return [(start, min(start + size, columns)) for start in range(0, columns, size)]


def _expand_group_values(
    values: torch.Tensor, columns: int, group_size: int
) -> torch.Tensor:
    """Broadcast ``[rows, groups]`` values onto ``[rows, columns]``."""

    size = _effective_group(columns, group_size)
    group_of_col = torch.arange(columns, device=values.device, dtype=torch.int64) // size
    return values[:, group_of_col]


def _min_with_index(values: torch.Tensor, dim: int = -1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Minimum values and the smallest index attaining each minimum."""

    min_value = values.amin(dim=dim, keepdim=True)
    mask = values == min_value
    positions = torch.arange(values.shape[dim], device=values.device, dtype=torch.int64)
    shape = [1] * values.ndim
    shape[dim] = values.shape[dim]
    positions = positions.view(shape).expand_as(values)
    big = torch.iinfo(torch.int64).max
    candidate = torch.where(mask, positions, torch.full_like(positions, big))
    min_index = candidate.amin(dim=dim)
    return min_value.squeeze(dim), min_index


def _damped_matrix(
    hessian: torch.Tensor, lam: float, dtype: torch.dtype
) -> torch.Tensor:
    """Return ``hessian + lam * I`` without materializing an identity matrix."""

    if hessian.dtype != dtype:
        hessian = hessian.to(dtype)
    if lam == 0.0:
        return hessian
    damped = hessian.clone()
    damped.diagonal().add_(lam)
    return damped


def _damped_hessian(
    hessian: torch.Tensor,
    damping: float,
    damping_space: str,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Return the shared damped Hessian when weight-space damping is active."""

    if damping_space != "weight" or damping == 0.0:
        return None
    lam = float(damping) * float(torch.diagonal(hessian).mean().item())
    if lam == 0.0:
        return None
    return _damped_matrix(hessian, lam, dtype)


def _projection_error(
    decoded: torch.Tensor,
    weight: torch.Tensor,
    score_hessian: torch.Tensor,
    *,
    chunk_elements: int = _PROJECTION_CHUNK_ELEMENT_BUDGET,
) -> float:
    """Packed projection error in FP64, computed over bounded row chunks."""

    rows, columns = weight.shape
    chunk_rows = max(1, chunk_elements // max(1, columns))
    total = 0.0
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        error = decoded[start:stop].to(torch.float64) - weight[start:stop].to(
            torch.float64
        )
        total += float((error * (error @ score_hessian)).sum().item())
        del error
    return total


def _as_2d(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional tensor.")
    return tensor


def _validate_affine(
    scales: torch.Tensor,
    offsets: torch.Tensor,
    rows: int,
    groups: int,
    name: str = "CDQuant",
) -> None:
    if tuple(scales.shape) != (rows, groups):
        raise ValueError(
            f"{name}: scales must have shape {(rows, groups)}, got {tuple(scales.shape)}."
        )
    if tuple(offsets.shape) != (rows, groups):
        raise ValueError(
            f"{name}: offsets must have shape {(rows, groups)}, got {tuple(offsets.shape)}."
        )
    if not bool(torch.isfinite(scales).all()):
        raise ValueError(f"{name}: scales contain non-finite values.")
    if not bool(torch.isfinite(offsets).all()):
        raise ValueError(f"{name}: offsets contain non-finite values.")
    if not bool((scales > 0).all()):
        raise ValueError(f"{name}: scales must be strictly positive.")


def _owc_cd_score(
    hessian_block: torch.Tensor,
    u_block: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """Quadratic change ``h^T H h + u^T h`` for one group update."""

    if h.ndim == 1:
        return (h @ hessian_block @ h) + (u_block @ h)
    quadratic = torch.einsum("...i,ij,...j->...", h, hessian_block, h)
    linear = (h * u_block).sum(dim=-1)
    return quadratic + linear


def cdquant_gradient(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    *,
    group_size: int,
    damping: float = 0.0,
    damping_space: str = "weight",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(objective, code-space gradient, curvature diagonal)``."""

    weight = _as_2d(weight, "weight")
    hessian = _as_2d(hessian, "hessian")
    codes = _as_2d(codes, "codes")
    rows, columns = weight.shape
    if hessian.shape != (columns, columns):
        raise ValueError(
            f"hessian must have shape {(columns, columns)}, got {tuple(hessian.shape)}."
        )
    if codes.shape != (rows, columns):
        raise ValueError(
            f"codes must have shape {(rows, columns)}, got {tuple(codes.shape)}."
        )
    groups = cdquant_group_count(columns, group_size)
    _validate_affine(scales, offsets, rows, groups)
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("CDQuant: weight contains non-finite values.")
    if not bool(torch.isfinite(hessian).all()):
        raise ValueError("CDQuant: Hessian contains non-finite values.")
    if damping_space not in ("weight", "code"):
        raise ValueError(
            f"damping_space must be 'weight' or 'code', got {damping_space!r}."
        )
    dtype = torch.float64 if torch.float64 in (weight.dtype, hessian.dtype) else torch.float32
    if weight.dtype != dtype:
        weight = weight.to(dtype)
    if hessian.dtype != dtype:
        hessian = hessian.to(dtype)
    scales_w = scales.to(dtype)
    offsets_w = offsets.to(dtype)
    codes_w = codes.to(dtype)
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("CDQuant: weight overflows the solver precision.")
    if not bool(torch.isfinite(hessian).all()):
        raise ValueError("CDQuant: Hessian overflows the solver precision.")
    if not bool(torch.isfinite(scales_w).all()) or not bool(torch.isfinite(offsets_w).all()):
        raise ValueError("CDQuant: scale or offset overflows the solver precision.")
    if not bool((scales_w > 0).all()):
        raise ValueError("CDQuant: scales must be strictly positive.")
    if not math.isfinite(float(damping)) or float(damping) < 0:
        raise ValueError("CDQuant damping must be finite and non-negative.")
    a = _expand_group_values(scales_w, columns, group_size)
    b = _expand_group_values(offsets_w, columns, group_size)
    e = a * codes_w + b - weight
    diag_h = torch.diagonal(hessian)
    lam = float(damping) * float(diag_h.mean().item()) if damping else 0.0
    if damping_space == "weight":
        a_mat = _damped_matrix(hessian, lam, dtype)
        ae = e @ a_mat
        loss = (e * ae).sum()
        gradient = 2.0 * a * ae
        curvature = a.square() * (diag_h + lam)
    else:
        he = e @ hessian
        loss = (e * he).sum() + lam * codes_w.square().sum()
        gradient = 2.0 * a * he + 2.0 * lam * codes_w
        curvature = a.square() * diag_h + lam
    return loss, gradient, curvature


def cdquant_loss(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    *,
    group_size: int,
    damping: float = 0.0,
    damping_space: str = "weight",
) -> torch.Tensor:
    loss, _, _ = cdquant_gradient(
        weight,
        hessian,
        codes,
        scales,
        offsets,
        group_size=group_size,
        damping=damping,
        damping_space=damping_space,
    )
    return loss


def _build_owc_candidates(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    gamma_grid: Sequence[float],
    scale_dtype: torch.dtype,
    scale_rounding: str,
    work_dtype: torch.dtype,
    dead_columns: Optional[torch.Tensor] = None,
):
    rows, columns = weight.shape
    if dead_columns is not None:
        dead = dead_columns.to(device=weight.device, dtype=torch.bool)
        if dead.shape != (columns,):
            raise ValueError(
                f"dead_columns must have shape ({columns},), got {tuple(dead.shape)}."
            )
    else:
        dead = None
    limit = 1 << bits
    denominator = float(limit - 1)
    gamma = torch.tensor(tuple(gamma_grid), dtype=work_dtype, device=weight.device)
    if gamma.ndim != 1 or gamma.numel() == 0:
        raise ValueError("CDQuant gamma_grid must be non-empty.")
    if not bool((torch.isfinite(gamma) & (gamma > 0) & (gamma <= 1)).all()):
        raise ValueError("CDQuant gamma_grid values must lie in (0, 1].")
    slices = _group_slices(columns, group_size)
    if (
        dead is None
        and weight.is_contiguous()
        and len(slices) > 1
        and all(stop - start == slices[0][1] - slices[0][0] for start, stop in slices)
    ):
        width = slices[0][1] - slices[0][0]
        count = len(slices)
        view_weight = weight.view(rows, count, width)
        vmin = view_weight.amin(dim=2)
        vmax = view_weight.amax(dim=2)
        span = (vmax - vmin).transpose(0, 1)
        constant = span == 0
        safe_span = torch.where(constant, torch.ones_like(span), span)
        a = gamma.view(1, 1, -1) * safe_span.unsqueeze(-1) / denominator
        a = torch.where(constant.unsqueeze(-1).expand_as(a), torch.ones_like(a), a)
        b = (
            vmin.transpose(0, 1)
            .unsqueeze(-1)
            .expand(-1, -1, gamma.numel())
            .clone()
        )
        stored_a = a.to(scale_dtype)
        stored_b = b.to(scale_dtype)
        valid = (stored_a > 0) & torch.isfinite(stored_a) & torch.isfinite(stored_b)
        if not bool(valid.any(dim=-1).all()):
            raise ValueError("CDQuant has no storable scale and offset for an input group.")
        if scale_rounding == "stored":
            a = stored_a.to(work_dtype)
            b = stored_b.to(work_dtype)
        a = torch.where(valid, a, 1)
        b = torch.where(valid, b, 0)
        values = view_weight.permute(1, 0, 2).unsqueeze(2)
        residual = values - b.unsqueeze(-1)
        residual.div_(a.unsqueeze(-1))
        residual.round_().clamp_(0, limit - 1)
        if bool(constant.any()):
            residual[constant] = 0
        residual.mul_(a.unsqueeze(-1)).add_(b.unsqueeze(-1))
        residual.neg_().add_(values)
        stack = {
            "residual": residual,
            "a": a,
            "b": b,
            "valid": valid,
            "constant": constant,
            "width": width,
            "slices": slices,
        }
        groups = []
        for group_index, (start, stop) in enumerate(slices):
            groups.append(
                {
                    "start": start,
                    "stop": stop,
                    "a": a[group_index],
                    "b": b[group_index],
                    "residual": residual[group_index],
                    "constant": constant[group_index],
                    "valid": valid[group_index],
                    "_stack": stack,
                }
            )
        return groups
    groups = []
    for start, stop in slices:
        values = weight[:, start:stop]
        dead_slice = None if dead is None else dead[start:stop]
        if dead_slice is not None and bool(dead_slice.any()):
            values = values.clone()
            values.masked_fill_(dead_slice.unsqueeze(0), 0.0)
            live_slice = ~dead_slice
            if bool(live_slice.any()):
                live_values = values[:, live_slice]
                vmin = live_values.amin(dim=1, keepdim=True)
                vmax = live_values.amax(dim=1, keepdim=True)
            else:
                vmin = torch.zeros((rows, 1), dtype=values.dtype, device=values.device)
                vmax = torch.zeros_like(vmin)
        else:
            vmin = values.amin(dim=1, keepdim=True)
            vmax = values.amax(dim=1, keepdim=True)
        span = vmax - vmin
        constant = span == 0
        safe_span = torch.where(constant, torch.ones_like(span), span)
        a = gamma.unsqueeze(0) * safe_span / denominator
        a = torch.where(constant.expand_as(a), torch.ones_like(a), a)
        b = vmin.expand(-1, gamma.numel()).clone()
        stored_a = a.to(scale_dtype)
        stored_b = b.to(scale_dtype)
        valid = (stored_a > 0) & torch.isfinite(stored_a) & torch.isfinite(stored_b)
        if not bool(valid.any(dim=1).all()):
            raise ValueError("CDQuant has no storable scale and offset for an input group.")
        if scale_rounding == "stored":
            a = stored_a.to(work_dtype)
            b = stored_b.to(work_dtype)
        # Keep invalid candidates out of the arithmetic as well as the selection.
        a = torch.where(valid, a, 1)
        b = torch.where(valid, b, 0)
        residual = values.unsqueeze(1) - b.unsqueeze(2)
        residual.div_(a.unsqueeze(2))
        residual.round_().clamp_(0, limit - 1)
        constant_rows = constant.squeeze(1)
        if bool(constant_rows.any()):
            residual[constant_rows] = 0
        residual.mul_(a.unsqueeze(2)).add_(b.unsqueeze(2))
        residual.neg_().add_(values.unsqueeze(1))
        groups.append(
            {
                "start": start,
                "stop": stop,
                "a": a,
                "b": b,
                "residual": residual,
                "constant": constant_rows,
                "valid": valid,
            }
        )
    return groups


def _shared_group_stack(groups):
    if not groups:
        return None
    stack = groups[0].get("_stack")
    if stack is None:
        return None
    for group in groups[1:]:
        if group.get("_stack") is not stack:
            return None
    return stack


def _stack_hessian_blocks(hessian: torch.Tensor, stack) -> torch.Tensor:
    blocks = stack.get("blocks")
    if blocks is None:
        blocks = torch.stack(
            [
                hessian[start:stop, start:stop]
                for start, stop in stack["slices"]
            ]
        )
        stack["blocks"] = blocks
    return blocks


def _candidate_group_batch(rows: int, gamma_count: int, width: int, count: int) -> int:
    """Bound one candidate batch to a quarter of the stored residual plane."""

    per_group = max(1, rows * gamma_count * width)
    total = per_group * count
    budget = min(
        _CANDIDATE_BATCH_ELEMENT_BUDGET,
        max(per_group, total // 4),
    )
    return min(count, max(1, budget // per_group))


def _assemble_residual(
    groups,
    gamma_indices: torch.Tensor,
    rows: int,
    columns: int,
    work_dtype: torch.dtype,
    device,
) -> torch.Tensor:
    residual = torch.empty((rows, columns), dtype=work_dtype, device=device)
    row_index = torch.arange(rows, device=device)
    for group_index, group in enumerate(groups):
        residual[:, group["start"] : group["stop"]] = group["residual"][
            row_index, gamma_indices[:, group_index]
        ]
    return residual


def _assemble_grid(
    weight: torch.Tensor,
    groups,
    gamma_indices: torch.Tensor,
    rows: int,
    columns: int,
    bits: int,
    work_dtype: torch.dtype,
    device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stack = _shared_group_stack(groups)
    if stack is not None:
        count = len(groups)
        width = stack["width"]
        if count * width == columns and weight.is_contiguous():
            selected = gamma_indices.transpose(0, 1)
            index = selected.unsqueeze(-1)
            selected_a = stack["a"].gather(2, index).squeeze(-1)
            selected_b = stack["b"].gather(2, index).squeeze(-1)
            scales = selected_a.transpose(0, 1).contiguous()
            offsets = selected_b.transpose(0, 1).contiguous()
            quotient = weight.view(rows, count, width) - offsets.unsqueeze(-1)
            quotient.div_(scales.unsqueeze(-1))
            quotient.round_().clamp_(0, (1 << bits) - 1)
            constant = stack["constant"].transpose(0, 1)
            if bool(constant.any()):
                quotient[constant] = 0
            return scales, offsets, quotient.to(torch.int64).reshape(rows, columns)
    scales = torch.empty((rows, len(groups)), dtype=work_dtype, device=device)
    offsets = torch.empty((rows, len(groups)), dtype=work_dtype, device=device)
    codes = torch.empty((rows, columns), dtype=torch.int64, device=device)
    row_index = torch.arange(rows, device=device)
    limit = 1 << bits
    for group_index, group in enumerate(groups):
        selected = gamma_indices[:, group_index]
        selected_a = group["a"][row_index, selected]
        selected_b = group["b"][row_index, selected]
        scales[:, group_index] = selected_a
        offsets[:, group_index] = selected_b
        start, stop = group["start"], group["stop"]
        quotient = weight[:, start:stop] - selected_b.unsqueeze(1)
        quotient.div_(selected_a.unsqueeze(1))
        quotient.round_().clamp_(0, limit - 1)
        if bool(group["constant"].any()):
            quotient[group["constant"]] = 0
        codes[:, start:stop] = quotient.to(torch.int64)
    return scales, offsets, codes


def _initial_gamma_indices(
    groups,
    hessian: torch.Tensor,
    init_mode: str,
    rows: int,
    work_dtype: torch.dtype,
    device,
) -> torch.Tensor:
    stack = _shared_group_stack(groups)
    if stack is not None:
        count = len(groups)
        width = stack["width"]
        residual = stack["residual"]
        gamma_count = residual.shape[2]
        batch = _candidate_group_batch(rows, gamma_count, width, count)
        blocks = _stack_hessian_blocks(hessian, stack)
        errors = torch.empty(
            (count, rows, gamma_count), dtype=work_dtype, device=device
        )
        for group_start in range(0, count, batch):
            group_stop = min(count, group_start + batch)
            batch_count = group_stop - group_start
            candidate = residual[group_start:group_stop]
            product = torch.bmm(
                candidate.reshape(batch_count, rows * gamma_count, width),
                blocks[group_start:group_stop],
            ).view(batch_count, rows, gamma_count, width)
            product.mul_(candidate)
            errors[group_start:group_stop] = product.sum(dim=-1)
            del candidate, product
        valid = stack["valid"]
        errors.masked_fill_(~valid | ~torch.isfinite(errors), float("inf"))
        if init_mode == "local":
            best_error, chosen = _min_with_index(errors, dim=-1)
            if not bool(torch.isfinite(best_error).all()):
                raise ValueError("CDQuant has no storable scale grid with finite error.")
            return chosen.transpose(0, 1).contiguous()
        if init_mode == "shared":
            total = errors.sum(dim=0)
            if not bool(torch.isfinite(total).any(dim=1).all()):
                raise ValueError(
                    "CDQuant has no shared storable scale grid with finite error."
                )
            _, chosen = _min_with_index(total, dim=-1)
            return chosen.unsqueeze(1).expand(rows, count).clone()
        raise ValueError(f"CDQuant init_mode must be 'local' or 'shared', got {init_mode!r}.")
    group_errors = []
    for group in groups:
        block = hessian[group["start"] : group["stop"], group["start"] : group["stop"]]
        residual = group["residual"]
        product = residual @ block
        product.mul_(residual)
        error = product.sum(dim=-1)
        group_errors.append(
            error.masked_fill(~group["valid"] | ~torch.isfinite(error), float("inf"))
        )
    count = len(groups)
    if init_mode == "local":
        indices = torch.empty((rows, count), dtype=torch.int64, device=device)
        for group_index, error in enumerate(group_errors):
            best_error, chosen = _min_with_index(error, dim=-1)
            if not bool(torch.isfinite(best_error).all()):
                raise ValueError("CDQuant has no storable scale grid with finite error.")
            indices[:, group_index] = chosen
        return indices
    if init_mode == "shared":
        total = torch.stack(group_errors, dim=0).sum(dim=0)
        if not bool(torch.isfinite(total).any(dim=1).all()):
            raise ValueError("CDQuant has no shared storable scale grid with finite error.")
        _, chosen = _min_with_index(total, dim=-1)
        return chosen.unsqueeze(1).expand(rows, count).clone()
    raise ValueError(f"CDQuant init_mode must be 'local' or 'shared', got {init_mode!r}.")


def _refine_gamma_indices(
    groups,
    gamma_indices: torch.Tensor,
    hessian: torch.Tensor,
    rows: int,
    columns: int,
    work_dtype: torch.dtype,
    device,
) -> Tuple[torch.Tensor, int, bool]:
    """Greedy OWC-CD refinement; returns (indices, updates, improved)."""

    group_count = len(groups)
    residual = _assemble_residual(
        groups, gamma_indices, rows, columns, work_dtype, device
    )
    u = -2.0 * (residual @ hessian)
    updates = 0
    improved = False
    stack = _shared_group_stack(groups)
    stack_ready = False
    if stack is not None:
        stack_ready = len(groups) * stack["width"] == columns
    if stack_ready:
        residual_stack = stack["residual"]
        valid_stack = stack["valid"]
        constant_stack = stack["constant"]
        invalid_stack = ~valid_stack | constant_stack.unsqueeze(-1)
        blocks = _stack_hessian_blocks(hessian, stack)
        gamma_count = residual_stack.shape[2]
        batch = _candidate_group_batch(
            rows, gamma_count, stack["width"], group_count
        )
        residual_view = residual.view(rows, group_count, stack["width"])
        u_view = u.view(rows, group_count, stack["width"])
    for _ in range(group_count):
        if stack_ready:
            stacked = torch.empty(
                (rows, group_count, gamma_count), dtype=work_dtype, device=device
            )
            for group_start in range(0, group_count, batch):
                group_stop = min(group_count, group_start + batch)
                batch_count = group_stop - group_start
                candidates = residual_stack[group_start:group_stop]
                old = (
                    residual_view[:, group_start:group_stop, :]
                    .permute(1, 0, 2)
                    .unsqueeze(2)
                )
                h = old - candidates
                del old
                product = torch.bmm(
                    h.reshape(batch_count, rows * gamma_count, stack["width"]),
                    blocks[group_start:group_stop],
                ).view(batch_count, rows, gamma_count, stack["width"])
                product.mul_(h)
                quadratic = product.sum(dim=-1)
                del product
                u_block = (
                    u_view[:, group_start:group_stop, :]
                    .permute(1, 0, 2)
                    .unsqueeze(2)
                )
                h.mul_(u_block)
                linear = h.sum(dim=-1)
                del h, u_block
                quadratic.add_(linear)
                del linear
                quadratic.masked_fill_(invalid_stack[group_start:group_stop], float("inf"))
                stacked[:, group_start:group_stop, :] = quadratic.permute(1, 0, 2)
                del candidates, quadratic
        else:
            invalid_masks = [
                ~group["valid"] | group["constant"].unsqueeze(1)
                for group in groups
            ]
            scores = []
            for group_index, group in enumerate(groups):
                start, stop = group["start"], group["stop"]
                old = residual[:, start:stop].unsqueeze(1)
                candidates = group["residual"]
                h = old - candidates
                block = hessian[start:stop, start:stop]
                u_block = u[:, start:stop].unsqueeze(1)
                product = h @ block
                product.mul_(h)
                quadratic = product.sum(dim=-1)
                h.mul_(u_block)
                linear = h.sum(dim=-1)
                quadratic.add_(linear)
                quadratic.masked_fill_(invalid_masks[group_index], float("inf"))
                scores.append(quadratic)
            stacked = torch.stack(scores, dim=1)  # [rows, groups, P]
        gamma_count = stacked.shape[-1]
        ordered = stacked.transpose(1, 2).reshape(rows, gamma_count * group_count)
        best_value, best_flat = _min_with_index(ordered, dim=-1)
        accepted = torch.isfinite(best_value) & (best_value < 0)
        if not bool(accepted.any()):
            break
        improved = True
        updates += int(accepted.sum().item())
        chosen_group = (best_flat % group_count).to(torch.int64)
        chosen_gamma = (best_flat // group_count).to(torch.int64)
        if stack_ready:
            accepted_rows = accepted.nonzero(as_tuple=False).flatten()
            selected_groups = chosen_group[accepted_rows]
            selected_gammas = chosen_gamma[accepted_rows]
            new = residual_stack[
                selected_groups, accepted_rows, selected_gammas
            ]
            old = residual_view[accepted_rows, selected_groups, :]
            delta = old - new
            residual_view[accepted_rows, selected_groups, :] = new
            gamma_indices[accepted_rows, selected_groups] = selected_gammas
            chosen_host = selected_groups.tolist()
            for group_index in range(group_count):
                positions = [
                    pos for pos, value in enumerate(chosen_host) if value == group_index
                ]
                if not positions:
                    continue
                pos_index = torch.tensor(
                    positions, dtype=torch.int64, device=device
                )
                rows_index = accepted_rows[pos_index]
                start, stop = groups[group_index]["start"], groups[group_index]["stop"]
                u[rows_index] += (
                    2.0 * (delta[pos_index] @ hessian[:, start:stop].t())
                )
            del accepted_rows, selected_groups, selected_gammas, new, old, delta
        else:
            for group_index, group in enumerate(groups):
                mask = accepted & (chosen_group == group_index)
                if not bool(mask.any()):
                    continue
                rows_index = mask.nonzero(as_tuple=False).flatten()
                start, stop = group["start"], group["stop"]
                old = residual[rows_index, start:stop].clone()
                selected = chosen_gamma[rows_index]
                new = group["residual"][rows_index, selected]
                h = old - new
                residual[rows_index, start:stop] = new
                gamma_indices[rows_index, group_index] = selected
                u[rows_index] += 2.0 * (h @ hessian[:, start:stop].t())
    return gamma_indices, updates, improved


def _objective_pair(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    *,
    group_size: int,
    damping: float,
    damping_space: str,
    work_dtype: torch.dtype,
    damped_hessian: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    columns = weight.shape[1]
    weight_w = weight.to(work_dtype)
    hessian_w = hessian.to(work_dtype)
    codes_w = codes.to(work_dtype)
    e = _expand_group_values(scales.to(work_dtype), columns, group_size)
    e.mul_(codes_w)
    b = _expand_group_values(offsets.to(work_dtype), columns, group_size)
    e.add_(b).sub_(weight_w)
    del b, weight_w
    diag_h = torch.diagonal(hessian_w)
    lam = float(damping) * float(diag_h.mean().item()) if damping else 0.0
    if damping_space == "weight":
        a_mat = (
            damped_hessian
            if damped_hessian is not None
            else _damped_matrix(hessian_w, lam, work_dtype)
        )
        ae = e @ a_mat
        del a_mat, codes_w
        ae.mul_(e)
        loss = ae.sum()
        del ae
    else:
        he = e @ hessian_w
        code_term = lam * codes_w.square().sum()
        del codes_w
        he.mul_(e)
        loss = he.sum() + code_term
        del he
    eh = e @ hessian_w
    eh.mul_(e)
    projection = eh.sum()
    del eh, e
    return loss, projection


def _recompute_gradient(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    codes: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    lam: float,
    damping_space: str,
    dtype: torch.dtype,
    damped_hessian: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    e = a * codes.to(dtype) + b - weight
    if damping_space == "weight":
        a_mat = (
            damped_hessian
            if damped_hessian is not None
            else _damped_matrix(hessian, lam, dtype)
        )
        gradient = 2.0 * a * (e @ a_mat)
        return e, gradient
    gradient = 2.0 * a * (e @ hessian) + 2.0 * lam * codes.to(dtype)
    return e, gradient


def _strict_decrease_mask(
    delta: torch.Tensor,
    weight: torch.Tensor,
    hessian: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    codes: torch.Tensor,
    chosen_i: torch.Tensor,
    chosen_r: torch.Tensor,
    *,
    damping: float,
    damping_space: str,
    work_dtype: torch.dtype,
) -> torch.Tensor:
    """Rows with a strict decrease; near-zero gains are rechecked in FP64."""

    negative = delta < 0
    if work_dtype == torch.float64 or not bool(negative.any()):
        return negative
    threshold = 1e-7 * max(1.0, float(delta.abs().max().item()))
    near = negative & (delta.abs() <= threshold)
    if not bool(near.any()):
        return negative
    rows = near.nonzero(as_tuple=False).flatten()
    w64 = weight[rows].double()
    h64 = hessian.double()
    a64 = a[rows].double()
    b64 = b[rows].double()
    q64 = codes[rows].double()
    i64 = chosen_i[rows]
    r64 = chosen_r[rows].double()
    lam64 = float(damping) * float(torch.diagonal(h64).mean().item()) if damping else 0.0
    q_new = q64.clone()
    q_new[torch.arange(q_new.shape[0], device=q_new.device), i64] = r64
    e_old = a64 * q64 + b64 - w64
    e_new = a64 * q_new + b64 - w64
    if damping_space == "weight":
        mat64 = _damped_matrix(h64, lam64, torch.float64)
        old_loss = (e_old * (e_old @ mat64)).sum(dim=1)
        new_loss = (e_new * (e_new @ mat64)).sum(dim=1)
    else:
        old_loss = (e_old * (e_old @ h64)).sum(dim=1) + lam64 * q64.square().sum(dim=1)
        new_loss = (e_new * (e_new @ h64)).sum(dim=1) + lam64 * q_new.square().sum(dim=1)
    result = negative.clone()
    result[rows] = (new_loss - old_loss) < 0
    return result


def _cd_steps(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    codes: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bits: int,
    damping: float,
    damping_space: str,
    max_steps: int,
    analytical: bool,
    work_dtype: torch.dtype,
    damped_hessian: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int]:
    """Run greedy coordinate descent with a fixed grid."""

    rows, columns = weight.shape
    limit = 1 << bits
    diag_h = torch.diagonal(hessian)
    lam = float(damping) * float(diag_h.mean().item()) if damping else 0.0
    if damping_space == "weight":
        a_mat = (
            damped_hessian
            if damped_hessian is not None
            else _damped_matrix(hessian, lam, work_dtype)
        )
    else:
        a_mat = hessian
    gradient_hessian = a_mat if damping_space == "weight" else None
    e, gradient = _recompute_gradient(
        weight, hessian, codes, a, b, lam=lam,
        damping_space=damping_space, dtype=work_dtype,
        damped_hessian=gradient_hessian,
    )
    updates = 0
    recompute_interval = 32
    for step in range(max_steps):
        if damping_space == "weight":
            curvature = a.square() * (diag_h + lam)
        else:
            curvature = a.square() * diag_h + lam
        if analytical:
            safe_curvature = torch.where(
                curvature > 0, curvature, torch.ones_like(curvature)
            )
            target = codes.to(work_dtype) - gradient / (2.0 * safe_curvature)
            target = target.clamp(0.0, float(limit - 1))
            floor_code = torch.floor(target)
            ceil_code = torch.ceil(target)
            delta_floor = floor_code - codes.to(work_dtype)
            delta_ceil = ceil_code - codes.to(work_dtype)
            change_floor = delta_floor.square() * curvature + delta_floor * gradient
            change_ceil = delta_ceil.square() * curvature + delta_ceil * gradient
            invalid = curvature <= 0
            if bool(invalid.any()):
                change_floor = torch.where(
                    invalid, torch.full_like(change_floor, float("inf")), change_floor
                )
                change_ceil = torch.where(
                    invalid, torch.full_like(change_ceil, float("inf")), change_ceil
                )
            choose_floor = (change_floor < change_ceil) | (
                (change_floor == change_ceil) & (floor_code <= ceil_code)
            )
            best_change = torch.where(choose_floor, change_floor, change_ceil)
            best_code = torch.where(choose_floor, floor_code, ceil_code).to(torch.int64)
            best_delta, best_coordinate = _min_with_index(best_change, dim=-1)
            chosen_r = best_code.gather(1, best_coordinate.unsqueeze(1)).squeeze(1)
        else:
            best_delta = torch.full(
                (rows,), float("inf"), dtype=work_dtype, device=weight.device
            )
            best_coordinate = torch.zeros((rows,), dtype=torch.int64, device=weight.device)
            chosen_r = torch.zeros((rows,), dtype=torch.int64, device=weight.device)
            for r in range(limit):
                delta_q = r - codes.to(work_dtype)
                change = delta_q.square() * curvature + delta_q * gradient
                invalid = curvature <= 0
                if bool(invalid.any()):
                    change = torch.where(
                        invalid, torch.full_like(change, float("inf")), change
                    )
                row_min, row_index = _min_with_index(change, dim=-1)
                better = (row_min < best_delta) | (
                    (row_min == best_delta) & (row_index < best_coordinate)
                )
                best_delta = torch.where(better, row_min, best_delta)
                best_coordinate = torch.where(better, row_index, best_coordinate)
                chosen_r = torch.where(
                    better, torch.full_like(chosen_r, r), chosen_r
                )
        accepted = _strict_decrease_mask(
            best_delta,
            weight,
            hessian,
            a,
            b,
            codes,
            best_coordinate,
            chosen_r,
            damping=damping,
            damping_space=damping_space,
            work_dtype=work_dtype,
        )
        if not bool(accepted.any()):
            break
        rows_index = accepted.nonzero(as_tuple=False).flatten()
        i_sel = best_coordinate[rows_index]
        r_sel = chosen_r[rows_index]
        q_old = codes[rows_index, i_sel]
        delta_q = (r_sel - q_old).to(work_dtype)
        a_sel = a[rows_index, i_sel]
        codes[rows_index, i_sel] = r_sel
        e[rows_index, i_sel] = e[rows_index, i_sel] + a_sel * delta_q
        columns_a = a_mat[:, i_sel].t()
        m_col = a[rows_index] * columns_a * a_sel.unsqueeze(1)
        if damping_space == "code":
            row_pos = torch.arange(rows_index.numel(), device=weight.device)
            m_col[row_pos, i_sel] = m_col[row_pos, i_sel] + lam
        gradient[rows_index] = gradient[rows_index] + 2.0 * delta_q.unsqueeze(1) * m_col
        updates += int(rows_index.numel())
        if (step + 1) % recompute_interval == 0:
            e, gradient = _recompute_gradient(
                weight, hessian, codes, a, b, lam=lam,
                damping_space=damping_space, dtype=work_dtype,
                damped_hessian=gradient_hessian,
            )
    e, gradient = _recompute_gradient(
        weight, hessian, codes, a, b, lam=lam,
        damping_space=damping_space, dtype=work_dtype,
        damped_hessian=gradient_hessian,
    )
    return codes, updates


def _code_tuple_table(limit: int, length: int, device) -> torch.Tensor:
    tuples = list(itertools.product(range(limit), repeat=length))
    return torch.tensor(tuples, dtype=torch.int64, device=device)


def _strict_decrease_block_mask(
    delta_score: torch.Tensor,
    weight: torch.Tensor,
    hessian: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    codes: torch.Tensor,
    chosen_block: torch.Tensor,
    chosen_codes: torch.Tensor,
    block_columns: torch.Tensor,
    block_valid: torch.Tensor,
    *,
    damping: float,
    damping_space: str,
    work_dtype: torch.dtype,
    lam: float,
) -> torch.Tensor:
    negative = delta_score < 0
    if work_dtype == torch.float64:
        return negative
    threshold = 1e-7 * torch.clamp(delta_score.abs().amax(), min=1.0)
    near = negative & (delta_score.abs() <= threshold)
    if not bool(near.any()):
        return negative
    rows = near.nonzero(as_tuple=False).flatten()
    w64 = weight[rows].double()
    h64 = hessian.double()
    a64 = a[rows].double()
    b64 = b[rows].double()
    q_old = codes[rows].double()
    q_new = q_old.clone()
    selected_cols = block_columns[chosen_block[rows]]
    selected_valid = block_valid[chosen_block[rows]]
    selected_codes = chosen_codes[rows]
    row_index = torch.arange(rows.numel(), device=rows.device)
    for position in range(block_columns.shape[1]):
        column = selected_cols[:, position].clamp_min(0)
        value = torch.where(
            selected_valid[:, position],
            selected_codes[:, position].double(),
            q_new[row_index, column],
        )
        q_new[row_index, column] = value
    e_old = a64 * q_old + b64 - w64
    e_new = a64 * q_new + b64 - w64
    if damping_space == "weight":
        mat64 = _damped_matrix(h64, lam, torch.float64)
        old_loss = (e_old * (e_old @ mat64)).sum(dim=1)
        new_loss = (e_new * (e_new @ mat64)).sum(dim=1)
    else:
        old_loss = (e_old * (e_old @ h64)).sum(dim=1) + lam * q_old.square().sum(dim=1)
        new_loss = (e_new * (e_new @ h64)).sum(dim=1) + lam * q_new.square().sum(dim=1)
    result = negative.clone()
    result[rows] = (new_loss - old_loss) < 0
    return result


def _bcd_steps(
    weight: torch.Tensor,
    matrix: torch.Tensor,
    hessian_original: torch.Tensor,
    codes: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bits: int,
    damping: float,
    damping_space: str,
    max_steps: int,
    block_size: int,
    seed: int,
    work_dtype: torch.dtype,
    record_partitions: bool,
    partitions: Optional[Sequence[Sequence[int]]] = None,
    damped_hessian: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, int, List[List[int]]]:
    rows, columns = weight.shape
    if block_size < 1 or block_size > 4:
        raise ValueError(f"CDQuant block_size must be between 1 and 4, got {block_size}.")
    if block_size > columns:
        block_size = columns
    limit = 1 << bits
    lam = float(damping) * float(torch.diagonal(hessian_original).mean().item()) if damping else 0.0
    if damping_space == "weight" and lam != 0.0:
        if damped_hessian is not None and matrix is hessian_original:
            effective_matrix = damped_hessian
        else:
            effective_matrix = _damped_matrix(matrix, lam, work_dtype)
    else:
        effective_matrix = matrix
    if damping_space == "weight" and lam != 0.0 and matrix is not hessian_original:
        gradient_matrix = _damped_matrix(hessian_original, lam, work_dtype)
    elif damping_space == "weight" and lam != 0.0:
        gradient_matrix = effective_matrix
    else:
        gradient_matrix = None
    generator = np.random.Generator(np.random.PCG64(int(seed)))
    replay = None
    if partitions is not None:
        replay = [[int(v) for v in partition] for partition in partitions]
        if len(replay) < max_steps:
            raise ValueError(
                f"CDQuant needs {max_steps} saved partitions, got {len(replay)}."
            )
    recorded: List[List[int]] = []
    updates = torch.zeros((), dtype=torch.int64, device=weight.device)
    e, gradient = _recompute_gradient(
        weight, hessian_original, codes, a, b, lam=lam,
        damping_space=damping_space, dtype=work_dtype,
        damped_hessian=gradient_matrix,
    )
    tuple_cache: Dict[Tuple[int, int], torch.Tensor] = {}
    recompute_interval = 16
    for step in range(max_steps):
        if replay is not None:
            permutation = replay[step]
            if sorted(permutation) != list(range(columns)):
                raise ValueError(
                    f"CDQuant saved partition {step} is not a permutation of "
                    f"0..{columns - 1}."
                )
        else:
            permutation = [int(v) for v in generator.permutation(columns)]
        if record_partitions:
            recorded.append(permutation)
        blocks = [
            tuple(sorted(permutation[start : start + block_size]))
            for start in range(0, columns, block_size)
        ]
        blocks = sorted(blocks)
        block_columns = torch.tensor(
            [block + (-1,) * (block_size - len(block)) for block in blocks],
            dtype=torch.int64,
            device=weight.device,
        )
        block_valid = block_columns >= 0
        best_score = torch.full(
            (rows,), float("inf"), dtype=work_dtype, device=weight.device
        )
        best_block = torch.full(
            (rows,), -1, dtype=torch.int64, device=weight.device
        )
        best_codes = torch.zeros(
            (rows, block_size), dtype=torch.int64, device=weight.device
        )
        length_groups: Dict[int, List[int]] = {}
        for block_index, block in enumerate(blocks):
            length_groups.setdefault(len(block), []).append(block_index)
        for length, block_indices in length_groups.items():
            key = (limit, length)
            code_table = tuple_cache.get(key)
            if code_table is None or code_table.device != weight.device:
                code_table = _code_tuple_table(limit, length, weight.device)
                tuple_cache[key] = code_table
            tuple_count = code_table.shape[0]
            block_ids = torch.tensor(
                block_indices, dtype=torch.int64, device=weight.device
            )
            group_columns = block_columns.index_select(0, block_ids)[:, :length]
            block_batch = max(
                1,
                _BCD_CANDIDATE_ELEMENT_BUDGET
                // max(1, rows * tuple_count * length),
            )
            for block_start in range(0, len(block_indices), block_batch):
                block_stop = min(len(block_indices), block_start + block_batch)
                batch_ids = block_ids[block_start:block_stop]
                batch_columns = group_columns[block_start:block_stop]
                batch_count = batch_ids.numel()
                row_chunk = max(
                    1,
                    min(
                        rows,
                        _BCD_CANDIDATE_ELEMENT_BUDGET
                        // max(1, batch_count * tuple_count * length),
                    ),
                )
                sub = effective_matrix[
                    batch_columns[:, :, None], batch_columns[:, None, :]
                ]
                for start_row in range(0, rows, row_chunk):
                    stop_row = min(rows, start_row + row_chunk)
                    q_chunk = codes[start_row:stop_row][:, batch_columns]
                    a_chunk = a[start_row:stop_row][:, batch_columns]
                    g_chunk = gradient[start_row:stop_row][:, batch_columns]
                    delta = (
                        code_table.to(work_dtype).unsqueeze(0).unsqueeze(0)
                        - q_chunk.to(work_dtype).unsqueeze(2)
                    )
                    linear = (
                        delta * g_chunk.unsqueeze(2)
                    ).sum(dim=-1)
                    code_penalty = None
                    if damping_space == "code":
                        code_penalty = lam * delta.square().sum(dim=-1)
                    delta.mul_(a_chunk.unsqueeze(2))
                    quadratic = torch.einsum(
                        "rbti,bij,rbtj->rbt", delta, sub, delta
                    )
                    if code_penalty is not None:
                        quadratic = quadratic + code_penalty
                    score = quadratic + linear
                    row_min, flat_index = _min_with_index(
                        score.reshape(stop_row - start_row, batch_count * tuple_count),
                        dim=-1,
                    )
                    block_offset = flat_index // tuple_count
                    tuple_index = flat_index % tuple_count
                    global_block = batch_ids[block_offset]
                    selected = code_table[tuple_index]
                    best_score_slice = best_score[start_row:stop_row]
                    best_block_slice = best_block[start_row:stop_row]
                    best_codes_slice = best_codes[start_row:stop_row, :length]
                    better = (row_min < best_score_slice) | (
                        (row_min == best_score_slice)
                        & (global_block < best_block_slice)
                    )
                    best_score[start_row:stop_row] = torch.where(
                        better, row_min, best_score_slice
                    )
                    best_block[start_row:stop_row] = torch.where(
                        better, global_block, best_block_slice
                    )
                    best_codes[start_row:stop_row, :length] = torch.where(
                        better.unsqueeze(1), selected, best_codes_slice
                    )
                    del (
                        q_chunk,
                        a_chunk,
                        g_chunk,
                        delta,
                        code_penalty,
                        quadratic,
                        linear,
                        score,
                        row_min,
                        flat_index,
                        block_offset,
                        tuple_index,
                        global_block,
                        selected,
                    )
                del sub
        accepted = _strict_decrease_block_mask(
            best_score,
            weight,
            hessian_original,
            a,
            b,
            codes,
            best_block,
            best_codes,
            block_columns,
            block_valid,
            damping=damping,
            damping_space=damping_space,
            work_dtype=work_dtype,
            lam=lam,
        )
        chosen_blocks = best_block.clamp_min(0)
        selected_columns = block_columns[chosen_blocks]
        selected_valid = block_valid[chosen_blocks]
        # Pad short tail blocks with a column outside their own block so every
        # scatter destination is either unique or carries the old value.
        padding_column = torch.zeros(
            (rows,), dtype=torch.int64, device=weight.device
        )
        for position in range(block_size):
            column = selected_columns[:, position]
            padding_column = torch.where(
                selected_valid[:, position] & (column == padding_column),
                padding_column + 1,
                padding_column,
            )
        safe_columns = torch.where(
            selected_valid, selected_columns, padding_column.unsqueeze(1)
        )
        row_valid = selected_valid & accepted.unsqueeze(1)
        old_codes = codes.gather(1, safe_columns)
        selected = torch.where(row_valid, best_codes, old_codes)
        delta_q = (selected - old_codes).to(work_dtype)
        a_sel = a.gather(1, safe_columns)
        codes.scatter_(1, safe_columns, selected)
        e.scatter_(1, safe_columns, e.gather(1, safe_columns) + a_sel * delta_q)
        contributions = torch.zeros_like(e)
        for position in range(block_size):
            weight_col = a_sel[:, position] * delta_q[:, position]
            contributions += (
                effective_matrix[safe_columns[:, position]]
                * weight_col.unsqueeze(1)
            )
        gradient.add_(2.0 * a * contributions)
        if damping_space == "code":
            code_term = torch.where(
                row_valid, 2.0 * lam * delta_q, torch.zeros_like(delta_q)
            )
            gradient.scatter_add_(1, safe_columns, code_term)
        updates.add_(accepted.sum(dtype=torch.int64))
        if (step + 1) % recompute_interval == 0:
            e, gradient = _recompute_gradient(
                weight, hessian_original, codes, a, b, lam=lam,
                damping_space=damping_space, dtype=work_dtype,
                damped_hessian=gradient_matrix,
            )
    e, gradient = _recompute_gradient(
        weight, hessian_original, codes, a, b, lam=lam,
        damping_space=damping_space, dtype=work_dtype,
        damped_hessian=gradient_matrix,
    )
    return codes, int(updates.item()), recorded


def _optimize_cdquant_codes(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    codes: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    damping: float = 0.0,
    cd_steps: int = 0,
    bcd_steps: int = 0,
    block_size: int = 2,
    seed: int = 0,
    analytical: bool = True,
    damping_space: str = "weight",
    work_dtype: Optional[torch.dtype] = None,
    record_partitions: bool = False,
    partitions: Optional[Sequence[Sequence[int]]] = None,
    damped_hessian: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    weight = _as_2d(weight, "weight")
    hessian = _as_2d(hessian, "hessian")
    codes = _as_2d(codes, "codes")
    rows, columns = weight.shape
    if hessian.shape != (columns, columns):
        raise ValueError(
            f"hessian must have shape {(columns, columns)}, got {tuple(hessian.shape)}."
        )
    if codes.shape != (rows, columns):
        raise ValueError(
            f"codes must have shape {(rows, columns)}, got {tuple(codes.shape)}."
        )
    if bits not in CDQUANT_BITS:
        raise ValueError(f"CDQuant bits must be one of {CDQUANT_BITS}, got {bits!r}.")
    if cd_steps < 0 or bcd_steps < 0:
        raise ValueError("CDQuant cd_steps and bcd_steps must be non-negative.")
    if work_dtype is None:
        work_dtype = torch.float64 if torch.float64 in (weight.dtype, hessian.dtype) else torch.float32
    work_dtype = _check_work_dtype(work_dtype)
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("CDQuant: weight contains non-finite values.")
    if not bool(torch.isfinite(hessian).all()):
        raise ValueError("CDQuant: Hessian contains non-finite values.")
    if not math.isfinite(float(damping)) or float(damping) < 0:
        raise ValueError("CDQuant damping must be finite and non-negative.")
    groups = cdquant_group_count(columns, group_size)
    _validate_affine(scales, offsets, rows, groups)
    limit = 1 << bits
    if bool(((codes < 0) | (codes >= limit)).any()):
        raise ValueError(f"CDQuant codes must lie in [0, {limit - 1}].")
    work_weight = weight.to(work_dtype)
    work_hessian = hessian.to(work_dtype)
    work_scales = scales.to(work_dtype)
    work_offsets = offsets.to(work_dtype)
    if not bool(torch.isfinite(work_weight).all()):
        raise ValueError("CDQuant: weight overflows the solver precision.")
    if not bool(torch.isfinite(work_hessian).all()):
        raise ValueError("CDQuant: Hessian overflows the solver precision.")
    if not bool(torch.isfinite(work_scales).all()) or not bool(
        torch.isfinite(work_offsets).all()
    ):
        raise ValueError("CDQuant: scale or offset overflows the solver precision.")
    if not bool((work_scales > 0).all()):
        raise ValueError("CDQuant: scales must be strictly positive.")
    work_codes = codes.to(torch.int64).clone()
    a = _expand_group_values(work_scales, columns, group_size)
    b = _expand_group_values(work_offsets, columns, group_size)
    shared_damped = (
        damped_hessian
        if damped_hessian is not None
        else _damped_hessian(work_hessian, damping, damping_space, work_dtype)
    )
    initial_loss, _ = _objective_pair(
        work_weight, work_hessian, work_codes, work_scales, work_offsets,
        group_size=group_size, damping=damping, damping_space=damping_space,
        work_dtype=work_dtype, damped_hessian=shared_damped,
    )
    cd_updates = 0
    bcd_updates = 0
    recorded_partitions: List[List[int]] = []
    if cd_steps:
        work_codes, cd_updates = _cd_steps(
            work_weight, work_hessian, work_codes, a, b,
            bits=bits, damping=damping, damping_space=damping_space,
            max_steps=cd_steps, analytical=analytical, work_dtype=work_dtype,
            damped_hessian=shared_damped,
        )
    loss_after_cd, _ = _objective_pair(
        work_weight, work_hessian, work_codes, work_scales, work_offsets,
        group_size=group_size, damping=damping, damping_space=damping_space,
        work_dtype=work_dtype, damped_hessian=shared_damped,
    )
    if bcd_steps:
        work_codes, bcd_updates, recorded_partitions = _bcd_steps(
            work_weight, work_hessian, work_hessian, work_codes, a, b,
            bits=bits, damping=damping, damping_space=damping_space,
            max_steps=bcd_steps, block_size=block_size, seed=seed,
            work_dtype=work_dtype, record_partitions=record_partitions,
            partitions=partitions, damped_hessian=shared_damped,
        )
    final_loss, _ = _objective_pair(
        work_weight, work_hessian, work_codes, work_scales, work_offsets,
        group_size=group_size, damping=damping, damping_space=damping_space,
        work_dtype=work_dtype, damped_hessian=shared_damped,
    )
    stats = {
        "cd_updates": int(cd_updates),
        "bcd_updates": int(bcd_updates),
        "loss_initial": float(initial_loss.item()),
        "loss_after_cd": float(loss_after_cd.item()),
        "loss_final": float(final_loss.item()),
    }
    if record_partitions:
        stats["partitions"] = recorded_partitions
    return work_codes, final_loss, stats


def optimize_cdquant_codes(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    codes: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    damping: float = 0.0,
    cd_steps: int = 0,
    bcd_steps: int = 0,
    block_size: int = 2,
    seed: int = 0,
    analytical: bool = True,
    damping_space: str = "weight",
    work_dtype: Optional[torch.dtype] = None,
    record_partitions: bool = False,
    partitions: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Optimize integer codes with CD followed by randomized-block BCD.

    Returns ``(codes, final_loss, stats)``.  The input code tensor is copied.
    """

    return _optimize_cdquant_codes(
        weight,
        hessian,
        scales,
        offsets,
        codes,
        bits=bits,
        group_size=group_size,
        damping=damping,
        cd_steps=cd_steps,
        bcd_steps=bcd_steps,
        block_size=block_size,
        seed=seed,
        analytical=analytical,
        damping_space=damping_space,
        work_dtype=work_dtype,
        record_partitions=record_partitions,
        partitions=partitions,
    )


def _solve_cdquant_rows(
    work_weight: torch.Tensor,
    work_hessian: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    gamma_grid: Sequence[float],
    damping: float,
    damping_space: str,
    owc_cd: bool,
    init_mode: str,
    effective_cd_steps: int,
    effective_bcd_steps: int,
    block_size: int,
    seed: int,
    analytical: bool,
    scale_dtype: torch.dtype,
    work_dtype: torch.dtype,
    scale_rounding: str,
    partitions: Optional[Sequence[Sequence[int]]],
    no_signal: bool,
    dead_columns: Optional[torch.Tensor] = None,
):
    """Solve one bounded row chunk; rows are independent under shared ``H``."""

    rows, columns = work_weight.shape
    groups = _build_owc_candidates(
        work_weight,
        bits=bits,
        group_size=group_size,
        gamma_grid=gamma_grid,
        scale_dtype=scale_dtype,
        scale_rounding=scale_rounding,
        work_dtype=work_dtype,
        dead_columns=dead_columns,
    )
    gamma_indices = _initial_gamma_indices(
        groups, work_hessian, init_mode, rows, work_dtype, work_weight.device
    )
    scales, offsets, codes = _assemble_grid(
        work_weight,
        groups,
        gamma_indices,
        rows,
        columns,
        bits,
        work_dtype,
        work_weight.device,
    )
    def _loss_projection(
        scales_now, offsets_now, codes_now, damped_hessian=None
    ):
        return _objective_pair(
            work_weight,
            work_hessian,
            codes_now,
            scales_now,
            offsets_now,
            group_size=group_size,
            damping=0.0 if no_signal else damping,
            damping_space=damping_space,
            work_dtype=work_dtype,
            damped_hessian=damped_hessian,
        )

    # Keep the initial objective's transient damped clone separate from the
    # OWC candidate planes, then share one damped Hessian after refinement.
    initial_loss, initial_projection = _loss_projection(
        scales, offsets, codes
    )
    owc_cd_updates = 0
    after_owc_cd_loss = initial_loss
    after_owc_cd_projection = initial_projection
    if owc_cd and not no_signal:
        gamma_indices, owc_cd_updates, _ = _refine_gamma_indices(
            groups, gamma_indices, work_hessian, rows, columns,
            work_dtype, work_weight.device,
        )
        scales, offsets, codes = _assemble_grid(
            work_weight,
            groups,
            gamma_indices,
            rows,
            columns,
            bits,
            work_dtype,
            work_weight.device,
        )
    del groups, gamma_indices
    shared_damped = (
        _damped_hessian(work_hessian, damping, damping_space, work_dtype)
        if not no_signal
        else None
    )
    if owc_cd and not no_signal:
        after_owc_cd_loss, after_owc_cd_projection = _loss_projection(
            scales, offsets, codes, shared_damped
        )

    scales_store = scales.to(scale_dtype)
    offsets_store = offsets.to(scale_dtype)
    if not bool(torch.isfinite(scales_store).all()) or not bool(
        torch.isfinite(offsets_store).all()
    ):
        raise ValueError("CDQuant scale or offset overflowed storage.")
    if not bool((scales_store > 0).all()):
        raise ValueError("CDQuant scale underflowed storage.")
    if scale_rounding == "stored":
        opt_scales = scales_store.to(work_dtype)
        opt_offsets = offsets_store.to(work_dtype)
    else:
        opt_scales = scales
        opt_offsets = offsets

    cd_updates = 0
    bcd_updates = 0
    final_loss = after_owc_cd_loss
    after_cd_loss = after_owc_cd_loss
    if not no_signal:
        if effective_cd_steps or effective_bcd_steps:
            opt_codes, final_loss, opt_stats = _optimize_cdquant_codes(
                work_weight,
                work_hessian,
                opt_scales,
                opt_offsets,
                codes,
                bits=bits,
                group_size=group_size,
                damping=damping,
                cd_steps=effective_cd_steps,
                bcd_steps=effective_bcd_steps,
                block_size=block_size,
                seed=seed,
                analytical=analytical,
                damping_space=damping_space,
                work_dtype=work_dtype,
                partitions=partitions,
                damped_hessian=shared_damped,
            )
            codes = opt_codes
            cd_updates = opt_stats["cd_updates"]
            bcd_updates = opt_stats["bcd_updates"]
            after_cd_loss = torch.tensor(
                opt_stats["loss_after_cd"], dtype=work_dtype, device=work_weight.device
            )

    packed = pack_cdquant_codes(codes, bits)
    decoded = decode_cdquant_weight(
        packed,
        scales_store,
        offsets_store,
        in_features=columns,
        group_size=group_size,
        bits=bits,
        out_features=rows,
        dtype=torch.float64 if work_dtype == torch.float64 else torch.float32,
    )
    stats = {
        "loss_initial": float(initial_loss.item()),
        "loss_after_owc_cd": float(after_owc_cd_loss.item()),
        "loss_after_cd": float(after_cd_loss.item()),
        "loss_final": float(final_loss.item()),
        "projection_initial": float(initial_projection.item()),
        "projection_after_owc_cd": float(after_owc_cd_projection.item()),
        "owc_cd_updates": int(owc_cd_updates),
        "cd_updates": int(cd_updates),
        "bcd_updates": int(bcd_updates),
    }
    return packed, scales_store, offsets_store, decoded, stats


def solve_cdquant_weight(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    gamma_grid: Optional[Sequence[float]] = None,
    damping: float = 0.01,
    damping_space: str = "weight",
    owc_cd: bool = True,
    init_mode: str = "local",
    cd_steps: Optional[int] = None,
    bcd_steps: Optional[int] = None,
    block_size: int = 2,
    seed: int = 0,
    analytical: bool = True,
    scale_dtype: Optional[torch.dtype] = torch.float16,
    work_dtype: torch.dtype = torch.float32,
    scale_rounding: str = "stored",
    partitions: Optional[Sequence[Sequence[int]]] = None,
) -> CDQuantQuantResult:
    """Run OWC -> OWC-CD -> CD -> BCD and return the packed payload."""

    weight = _as_2d(weight, "weight")
    hessian = _as_2d(hessian, "hessian")
    rows, columns = weight.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("CDQuant requires a non-empty weight matrix.")
    if hessian.shape != (columns, columns):
        raise ValueError(
            f"hessian must have shape {(columns, columns)}, got {tuple(hessian.shape)}."
        )
    if bits not in CDQUANT_BITS:
        raise ValueError(f"CDQuant bits must be one of {CDQUANT_BITS}, got {bits!r}.")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("CDQuant: weight contains non-finite values.")
    if not bool(torch.isfinite(hessian).all()):
        raise ValueError("CDQuant: Hessian contains non-finite values.")
    if group_size != -1 and group_size <= 0:
        raise ValueError(f"CDQuant group_size must be -1 or positive, got {group_size!r}.")
    if gamma_grid is None:
        gamma_grid = CDQUANT_GAMMA_GRID
    if not math.isfinite(float(damping)) or damping < 0:
        raise ValueError("CDQuant damping must be finite and non-negative.")
    if damping_space not in ("weight", "code"):
        raise ValueError(
            f"damping_space must be 'weight' or 'code', got {damping_space!r}."
        )
    work_dtype = _check_work_dtype(work_dtype)
    scale_dtype = _check_scale_dtype(scale_dtype)
    if scale_dtype is None:
        scale_dtype = work_dtype
    if scale_rounding not in ("stored", "exact"):
        raise ValueError(
            f"CDQuant scale_rounding must be 'stored' or 'exact', got {scale_rounding!r}."
        )
    work_hessian = hessian.to(work_dtype)
    score_hessian = hessian.to(torch.float64)
    if not bool(torch.isfinite(work_hessian).all()):
        raise ValueError("CDQuant: Hessian overflows the solver precision.")
    no_signal = not bool(torch.diagonal(score_hessian).any())
    hessian_diagonal = torch.diagonal(score_hessian)
    dead_columns = (hessian_diagonal <= 0) | ~torch.isfinite(hessian_diagonal)
    if bool(dead_columns.any()) and not bool(dead_columns.all()):
        dead_columns = dead_columns.to(device=weight.device)
    else:
        dead_columns = None
    effective_cd_steps = columns if cd_steps is None else int(cd_steps)
    effective_bcd_steps = columns if bcd_steps is None else int(bcd_steps)
    gamma_grid = tuple(float(v) for v in gamma_grid)

    elements_per_row = max(1, len(gamma_grid) * columns)
    rows_per_chunk = max(
        1,
        min(
            _ROW_CHUNK_ELEMENT_BUDGET // elements_per_row,
            _DECODE_CHUNK_ELEMENT_BUDGET // columns,
        ),
    )
    groups = cdquant_group_count(columns, group_size)
    packed = torch.empty(
        (rows, packed_bytes(columns, bits)), dtype=torch.uint8, device=weight.device
    )
    scales_store = torch.empty(
        (rows, groups), dtype=scale_dtype, device=weight.device
    )
    offsets_store = torch.empty(
        (rows, groups), dtype=scale_dtype, device=weight.device
    )
    quantized_weight = torch.empty(
        (rows, columns), dtype=weight.dtype, device=weight.device
    )
    totals = {
        "loss_initial": 0.0,
        "loss_after_owc_cd": 0.0,
        "loss_after_cd": 0.0,
        "loss_final": 0.0,
        "projection_initial": 0.0,
        "projection_after_owc_cd": 0.0,
        "projection_final": 0.0,
        "owc_cd_updates": 0,
        "cd_updates": 0,
        "bcd_updates": 0,
    }
    for start in range(0, rows, rows_per_chunk):
        stop = min(rows, start + rows_per_chunk)
        work_weight = weight[start:stop].to(work_dtype)
        if not bool(torch.isfinite(work_weight).all()):
            raise ValueError("CDQuant: weight overflows the solver precision.")
        if dead_columns is not None:
            work_weight = work_weight.clone()
            work_weight.masked_fill_(dead_columns.unsqueeze(0), 0.0)
        chunk_packed, chunk_scales, chunk_offsets, chunk_decoded, stats = _solve_cdquant_rows(
            work_weight,
            work_hessian,
            bits=bits,
            group_size=group_size,
            gamma_grid=gamma_grid,
            damping=damping,
            damping_space=damping_space,
            owc_cd=owc_cd,
            init_mode=init_mode,
            effective_cd_steps=effective_cd_steps,
            effective_bcd_steps=effective_bcd_steps,
            block_size=block_size,
            seed=seed,
            analytical=analytical,
            scale_dtype=scale_dtype,
            work_dtype=work_dtype,
            scale_rounding=scale_rounding,
            partitions=partitions,
            no_signal=no_signal,
            dead_columns=dead_columns,
        )
        packed[start:stop] = chunk_packed
        scales_store[start:stop] = chunk_scales
        offsets_store[start:stop] = chunk_offsets
        quantized_weight[start:stop] = chunk_decoded
        del chunk_packed, chunk_scales, chunk_offsets
        for key, value in stats.items():
            totals[key] += value
        projection = _projection_error(
            chunk_decoded, weight[start:stop], score_hessian
        )
        if not math.isfinite(projection):
            raise ValueError("CDQuant: the packed projection error is not finite.")
        totals["projection_final"] += projection
        del chunk_decoded

    stats = {
        **{key: float(value) for key, value in totals.items() if key.startswith(("loss", "projection"))},
        "owc_cd_updates": int(totals["owc_cd_updates"]),
        "cd_updates": int(totals["cd_updates"]),
        "bcd_updates": int(totals["bcd_updates"]),
        "no_signal": no_signal,
        "layout_version": CDQUANT_LAYOUT_VERSION,
        "gamma_grid": gamma_grid,
    }
    return CDQuantQuantResult(
        codes=packed,
        scales=scales_store,
        offsets=offsets_store,
        quantized_weight=quantized_weight,
        in_features=columns,
        out_features=rows,
        bits=bits,
        group_size=group_size,
        stats=stats,
    )


class CDQuant:
    """CDQuant quantizer for one ``nn.Linear`` / ``Conv1D`` layer."""

    def __init__(self, module: nn.Module, qcfg: Optional[CDQuantConfig] = None):
        self.qcfg = qcfg if qcfg is not None else CDQuantConfig()
        if isinstance(module, NamedModule):
            self._named_module = module
            self.layer = module.module
            self.name = module.name
        else:
            self._named_module = None
            self.layer = module
            self.name = getattr(module, "name", module.__class__.__name__)
        self._validate_module(self.layer)
        weight = self.layer.weight
        if is_conv1d(self.layer):
            self.rows, self.columns = weight.shape[1], weight.shape[0]
        else:
            self.rows, self.columns = weight.shape[0], weight.shape[1]
        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0
        self.lock = threading.Lock()
        self.H2: Optional[torch.Tensor] = None
        self._device_hessian_partials: Dict[torch.device, torch.Tensor] = {}
        self._device_sample_counts: Dict[torch.device, int] = {}
        self._materialized_samples = 0
        self.fallback = getattr(self.qcfg, "fallback", None)
        self.fallback_used = False
        self.expected_nsamples: Optional[float] = None
        self.quant_result: Optional[CDQuantQuantResult] = None

    @staticmethod
    def _validate_module(module: nn.Module) -> None:
        if not (isinstance(module, nn.Linear) or is_conv1d(module)):
            raise ValueError(
                "CDQuant supports only `nn.Linear` and `transformers.Conv1D` layers, got "
                f"`{module.__class__.__name__}`."
            )

    def free(self) -> None:
        self.H2 = None
        self._materialized_samples = 0
        self._device_hessian_partials.clear()
        self._device_sample_counts.clear()

    needs_module_output = False

    @property
    def module(self) -> nn.Module:
        return self.layer

    @torch.no_grad()
    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate the calibration Hessian ``H = X^T X`` in FP64."""

        del out, batch_index
        if inp.dim() == 0:
            raise ValueError("CDQuant.add_batch expects an input with at least one dimension.")
        if inp.shape[-1] != self.columns:
            raise ValueError(
                f"CDQuant.add_batch expected {self.columns} input features, got {inp.shape[-1]}."
            )
        rows = inp.reshape(-1, self.columns).to(_HESSIAN_DTYPE)
        if row_weights is not None:
            weights = row_weights.reshape(-1).to(device=rows.device, dtype=torch.float64)
            if weights.numel() != rows.shape[0]:
                raise ValueError(
                    f"CDQuant.add_batch row_weights has {weights.numel()} entries, "
                    f"expected {rows.shape[0]}."
                )
            if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
                raise ValueError("CDQuant.add_batch row_weights must be finite and non-negative.")
            rows = rows * weights.sqrt().unsqueeze(1)
        inp = rows.t()
        device = inp.device
        with self.lock:
            self.fwd_counter += 1
            partial = self._device_hessian_partials.get(device)
            if partial is None:
                partial = torch.zeros(
                    (self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=device
                )
                self._device_hessian_partials[device] = partial
            partial.addmm_(inp, inp.t(), beta=1.0, alpha=1.0)
            self._device_sample_counts[device] = (
                self._device_sample_counts.get(device, 0) + inp.shape[1]
            )
            self.nsamples += inp.shape[1]

    def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        """Merge per-device partials into one summed Hessian."""

        target = torch.device(self.dev if target_device is None else target_device)
        with self.lock:
            return self._materialize_hessian(target)

    def _materialize_hessian(self, target: torch.device) -> torch.Tensor:
        pending = sum(self._device_sample_counts.values())
        if pending == 0:
            if self.H2 is not None:
                return safe_move_to(self.H2, target, dtype=_HESSIAN_DTYPE)
            return torch.zeros(
                (self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target,
            )
        if self.H2 is not None:
            merged = safe_move_to(self.H2, target, dtype=_HESSIAN_DTYPE, copy=True)
        else:
            merged = torch.zeros(
                (self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target
            )
        for device in sorted(self._device_hessian_partials, key=_device_reduction_key):
            partial = self._device_hessian_partials[device]
            merged.add_(safe_move_to(partial, target, dtype=_HESSIAN_DTYPE))
        self.H2 = merged
        self._materialized_samples += pending
        self._device_hessian_partials.clear()
        self._device_sample_counts.clear()
        return self.H2

    def adopt_hessian_from(self, leader: "CDQuant") -> None:
        """Replace this task's Hessian with a private copy of ``leader``'s."""

        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"CDQuant: cannot share a Hessian from `{leader.name}` ({leader.columns} columns) "
                f"with `{self.name}` ({self.columns} columns)."
            )
        with leader.lock:
            source = leader._materialize_hessian(self.dev)
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
            materialized_samples = leader._materialized_samples
            copy = safe_move_to(
                source.detach(), self.dev, dtype=_HESSIAN_DTYPE, copy=True
            )
        with self.lock:
            self.H2 = copy
            self.nsamples = nsamples
            self.fwd_counter = fwd_counter
            self._materialized_samples = materialized_samples
            self._device_hessian_partials.clear()
            self._device_sample_counts.clear()

    def _layer_weight(self) -> torch.Tensor:
        weight = self.layer.weight.data
        if is_conv1d(self.layer):
            weight = weight.t()
        return weight.float()

    def _target_dtype(self) -> torch.dtype:
        dtype = self.layer.weight.data.dtype
        return dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32

    @staticmethod
    def _hessian_is_usable(hessian: torch.Tensor) -> bool:
        return bool(torch.isfinite(hessian).all())

    @torch.no_grad()
    def quantize(self) -> Tuple[CDQuantQuantResult, float, float]:
        """Run CDQuant and return ``(result, duration_seconds, loss)``."""

        start = time.time()
        if self.nsamples == 0 and not self._use_fallback():
            raise ValueError(
                f"CDQuant: `{self.name}` has no calibration samples; refusing an empty solve."
            )
        hessian = None if self._use_fallback() else self.materialize_hessian(self.dev)
        weight = self._layer_weight().to(self.dev)
        result, loss = self.quantize_weight(weight, hessian, owns_hessian=True)
        duration = time.time() - start
        result.stats["loss"] = loss
        result.stats["nsamples"] = self.nsamples
        result.stats["duration"] = duration
        self.quant_result = result
        return result, duration, loss

    @torch.no_grad()
    def quantize_weight(
        self,
        weight: torch.Tensor,
        hessian: Optional[torch.Tensor],
        target_dtype: Optional[torch.dtype] = None,
        *,
        owns_hessian: bool = False,
    ) -> Tuple[CDQuantQuantResult, float]:
        """Quantize one weight matrix ``[out, in]`` with ``hessian`` ``[in, in]``."""

        target_dtype = self._target_dtype() if target_dtype is None else target_dtype
        del owns_hessian
        device = weight.device
        with torch.autocast(device_type=device.type, enabled=False):
            rows, columns = weight.shape
            qcfg = self.qcfg
            self.fallback_used = False
            fallback_requested = self._use_fallback()
            if fallback_requested:
                self.fallback_used = True
                log.warn(
                    f"CDQuant: `{self.name}` observed {self.nsamples} calibration tokens, below the "
                    f"configured fallback {self.fallback!r}; using an identity Hessian."
                )
                hessian = torch.eye(columns, dtype=torch.float64, device=device)
            else:
                if hessian is None:
                    raise ValueError("CDQuant requires a calibration Hessian.")
                hessian = hessian.to(device=device, dtype=torch.float64)
                if not self._hessian_is_usable(hessian):
                    raise ValueError(
                        f"CDQuant: `{self.name}` has a non-finite Hessian; "
                        "refusing to quantize with invalid calibration statistics."
                    )
            result = solve_cdquant_weight(
                weight.to(device=device, dtype=torch.float32),
                hessian,
                bits=int(qcfg.bits),
                group_size=int(qcfg.group_size),
                damping=float(qcfg.damping),
                damping_space=str(qcfg.damping_space),
                owc_cd=bool(qcfg.owc_cd) and not fallback_requested,
                init_mode=str(qcfg.init_mode),
                cd_steps=qcfg.cd_steps,
                bcd_steps=qcfg.bcd_steps,
                block_size=int(qcfg.block_size),
                seed=int(qcfg.seed),
                analytical=bool(qcfg.analytical),
                scale_dtype=torch.float16,
                work_dtype=torch.float32,
                scale_rounding=str(qcfg.scale_rounding),
            )
            result.stats["fallback"] = self.fallback_used
            result.stats["damp"] = float(qcfg.damping)
            result.stats["layout_version"] = CDQUANT_LAYOUT_VERSION
            energy = 0.0
            energy_rows = max(1, _ENERGY_CHUNK_ELEMENT_BUDGET // columns)
            for energy_start in range(0, rows, energy_rows):
                energy_stop = min(rows, energy_start + energy_rows)
                work_chunk = weight[energy_start:energy_stop].to(
                    device=device, dtype=torch.float64
                )
                energy += float(
                    (work_chunk * (work_chunk @ hessian)).sum().item()
                )
                del work_chunk
            projection = result.stats["projection_final"]
            relative = relative_error_from_energies(projection, energy)
            result.quantized_weight = result.quantized_weight.to(target_dtype)
            if not bool(torch.isfinite(result.quantized_weight).all()):
                raise ValueError("CDQuant: decoded weight overflows the calibration replay dtype.")
            return result, float(relative)

    def _use_fallback(self) -> bool:
        return should_use_fallback(self.fallback, float(self.nsamples), self.expected_nsamples)
