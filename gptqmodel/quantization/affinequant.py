# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room AffineQuant transformation and calibration math.

The implementation follows arXiv:2403.12544v1 (AffineQuant): an invertible
affine transform ``A`` and channel translation ``delta`` are learned against
the dense block output, using a gradual mask to limit off-diagonal updates
during training. Weights are quantized on an affine group grid after
the transform and the inverse is applied to activations online. No author code
is used.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

from ..nn_modules.qlinear._numerics import fp32_epilogue_context
from .affinequant_codec import SUPPORTED_BITS as _SUPPORTED_BITS


_INVERTIBLE_RESIDUAL = 1e-9
_MIN_SCALE = 1e-5
_MAX_SCALE = 1e4
_CHUNK_ELEMENTS = 1 << 21


class AffineQuantError(ValueError):
    """Invalid AffineQuant configuration, data or numerical state."""


@dataclass
class AffineQuantTargetSpec:
    """One linear projection optimized by the block trainer."""

    name: str
    bits: int
    group_size: int
    sym: bool
    use_matrix: bool = True
    use_shift: bool = True
    lwc: bool = True
    mask_block_size: Optional[int] = None


@dataclass
class AffineQuantTargetResult:
    """Folded transform, inverse and transformed weight for one projection.

    ``transform`` and ``inverse`` are square matrices for matrix transforms
    and one-dimensional vectors for diagonal transforms.
    """

    name: str
    transform: torch.Tensor
    inverse: torch.Tensor
    shift: torch.Tensor
    transformed_weight: torch.Tensor
    folded_bias: Optional[torch.Tensor]
    stats: Dict[str, Any] = field(default_factory=dict)
    clipping_bounds: Optional[Tuple[torch.Tensor, torch.Tensor]] = None


# ---------------------------------------------------------------------------
# Validation helpers


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_bits(bits: Any) -> int:
    if not _is_int(bits) or bits not in _SUPPORTED_BITS:
        raise AffineQuantError(f"AffineQuant bits must be one of {_SUPPORTED_BITS}, got {bits!r}.")
    return int(bits)


def _validate_group_size(group_size: Any) -> int:
    if group_size is None:
        return -1
    if not _is_int(group_size) or group_size == 0 or group_size < -1:
        raise AffineQuantError(f"AffineQuant group_size must be -1 or a positive integer, got {group_size!r}.")
    return int(group_size)


def _validate_alpha(alpha: Any) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise AffineQuantError(f"AffineQuant alpha must be a finite number, got {alpha!r}.")
    value = float(alpha)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise AffineQuantError(f"AffineQuant alpha must lie in [0, 1], got {alpha!r}.")
    return value


def _validate_stability_factor(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AffineQuantError(f"AffineQuant stability_factor must be a finite number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0 or number > 1.0:
        raise AffineQuantError(f"AffineQuant stability_factor must lie in (0, 1], got {value!r}.")
    return number


def _validate_min_scale(min_scale: Any) -> float:
    if isinstance(min_scale, bool) or not isinstance(min_scale, (int, float)):
        raise AffineQuantError(f"AffineQuant min_scale must be a finite positive number, got {min_scale!r}.")
    value = float(min_scale)
    if not math.isfinite(value) or value <= 0.0:
        raise AffineQuantError(f"AffineQuant min_scale must be finite and positive, got {min_scale!r}.")
    return value


def _validate_tensor_weight(weight: Any, *, name: str = "weight") -> torch.Tensor:
    if not torch.is_tensor(weight):
        raise AffineQuantError(f"AffineQuant {name} must be a torch.Tensor.")
    if weight.ndim != 2:
        raise AffineQuantError(f"AffineQuant {name} must be 2D [out, in], got shape {tuple(weight.shape)}.")
    if not weight.is_floating_point():
        raise AffineQuantError(f"AffineQuant {name} must be a floating tensor.")
    if weight.numel() == 0:
        raise AffineQuantError(f"AffineQuant {name} must be non-empty.")
    return weight


def _ensure_finite_tensor(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.ndim == 2:
        rows, columns = int(tensor.shape[0]), int(tensor.shape[1])
        rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
        for start_row in range(0, rows, rows_per_chunk):
            stop_row = min(start_row + rows_per_chunk, rows)
            if not bool(torch.isfinite(tensor[start_row:stop_row]).all()):
                raise AffineQuantError(f"AffineQuant {name} contains non-finite values.")
        return
    if not bool(torch.isfinite(tensor).all()):
        raise AffineQuantError(f"AffineQuant {name} contains non-finite values.")


# ---------------------------------------------------------------------------
# Group grid helpers


def _group_count(in_features: int, group_size: int) -> int:
    if group_size <= 0 or group_size >= in_features:
        return 1
    return int(math.ceil(in_features / group_size))


def _group_min_max(work: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-group minimum/maximum over contiguous input channels."""

    rows, columns = work.shape
    if group_size <= 0 or group_size >= columns:
        return work.amin(dim=1, keepdim=True), work.amax(dim=1, keepdim=True)
    full = columns // group_size
    remainder = columns % group_size
    mins: List[torch.Tensor] = []
    maxs: List[torch.Tensor] = []
    if full > 0:
        chunk = work[:, : full * group_size].reshape(rows, full, group_size)
        mins.append(chunk.amin(dim=2))
        maxs.append(chunk.amax(dim=2))
    if remainder > 0:
        tail = work[:, full * group_size :]
        mins.append(tail.amin(dim=1, keepdim=True))
        maxs.append(tail.amax(dim=1, keepdim=True))
    if len(mins) == 1:
        return mins[0], maxs[0]
    return torch.cat(mins, dim=1), torch.cat(maxs, dim=1)


def _group_index(in_features: int, group_size: int, *, device: torch.device) -> torch.Tensor:
    if group_size <= 0 or group_size >= in_features:
        return torch.zeros(in_features, dtype=torch.long, device=device)
    return torch.arange(in_features, dtype=torch.long, device=device) // int(group_size)


def _prepare_factor(
    factor: Any,
    shape: Tuple[int, int],
    *,
    dtype: torch.dtype,
    device: torch.device,
    name: str,
) -> Optional[torch.Tensor]:
    if factor is None:
        return None
    if not torch.is_tensor(factor):
        tensor = torch.as_tensor(factor, dtype=dtype, device=device)
    else:
        tensor = factor.to(device=device, dtype=dtype)
    if not bool(torch.isfinite(tensor).all()):
        raise AffineQuantError(f"AffineQuant {name} contains non-finite values.")
    try:
        return torch.broadcast_to(tensor, shape)
    except RuntimeError as exc:
        raise AffineQuantError(f"AffineQuant {name} shape {tuple(tensor.shape)} cannot broadcast to {shape}.") from exc


def _grid_bounds(
    work: torch.Tensor,
    *,
    group_size: int,
    low_factor: Optional[torch.Tensor] = None,
    up_factor: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, columns = work.shape
    groups = _group_count(columns, group_size)
    raw_min, raw_max = _group_min_max(work, group_size)
    # The grid must be treated as a constant for straight-through weight
    # gradients; only the learned LWC factors keep their gradient path.
    grid_min = raw_min.detach()
    grid_max = raw_max.detach()

    if low_factor is not None:
        factor = _prepare_factor(low_factor, (rows, groups), dtype=work.dtype, device=work.device, name="low_factor")
        low_scaled = grid_min * torch.sigmoid(factor)
    else:
        low_scaled = grid_min
    if up_factor is not None:
        factor = _prepare_factor(up_factor, (rows, groups), dtype=work.dtype, device=work.device, name="up_factor")
        high_scaled = grid_max * torch.sigmoid(factor)
    else:
        high_scaled = grid_max
    return low_scaled, high_scaled


def _grid_params(
    work: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    sym: bool,
    low_factor: Optional[torch.Tensor] = None,
    up_factor: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-group scales and integer zero points on ``work``'s dtype."""

    low_scaled, high_scaled = _grid_bounds(work, group_size=group_size, low_factor=low_factor, up_factor=up_factor)
    return _grid_params_from_bounds(low_scaled, high_scaled, bits=bits, sym=sym)


def _grid_params_from_bounds(
    low_scaled: torch.Tensor,
    high_scaled: torch.Tensor,
    *,
    bits: int,
    sym: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build per-group scales and integer zero points from clipped bounds."""

    maxq = float((1 << bits) - 1)
    if sym:
        z0 = float((1 << (bits - 1)) - 1)
        peak = torch.maximum(low_scaled.abs(), high_scaled.abs())
        raw_scale = (peak / z0).clamp(min=_MIN_SCALE, max=_MAX_SCALE)
        scale = torch.where(peak == 0, torch.ones_like(raw_scale), raw_scale)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        zero = torch.full_like(scale, z0)
        return scale, zero

    zero_tensor = torch.zeros_like(low_scaled)
    low = torch.minimum(low_scaled, zero_tensor)
    high = torch.maximum(high_scaled, zero_tensor)
    span = high - low
    safe_span = torch.where(span == 0, torch.ones_like(span), span)
    raw_scale = (safe_span / maxq).clamp(min=_MIN_SCALE, max=_MAX_SCALE)
    scale = torch.where(span == 0, torch.ones_like(raw_scale), raw_scale)
    zero = torch.round(((-low) / scale).clamp(min=0.0, max=maxq))
    zero = torch.where(span == 0, torch.zeros_like(zero), zero)
    return scale, zero.detach()


def _quantize_with_grid(
    work: torch.Tensor,
    scale_groups: torch.Tensor,
    zero_groups: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    learn: bool,
) -> torch.Tensor:
    columns = work.shape[1]
    maxq = float((1 << bits) - 1)
    index = _group_index(columns, group_size, device=work.device)
    scale_col = scale_groups.index_select(1, index)
    zero_col = zero_groups.index_select(1, index)
    scaled = work / scale_col
    rounded = torch.round(scaled)
    if learn:
        codes = scaled + (rounded - scaled).detach()
    else:
        codes = rounded
    codes = (codes + zero_col).clamp(min=0.0, max=maxq)
    return scale_col * (codes - zero_col)


# ---------------------------------------------------------------------------
# Initialization and gradual mask


def initial_diagonal(
    activation_peaks: torch.Tensor,
    weight_peaks: torch.Tensor,
    *,
    alpha: float = 0.5,
    min_scale: float = 1e-5,
) -> torch.Tensor:
    """Initialize diagonal scales from activation/weight channel peaks."""

    alpha = _validate_alpha(alpha)
    min_scale = _validate_min_scale(min_scale)
    if not torch.is_tensor(activation_peaks) or not torch.is_tensor(weight_peaks):
        raise AffineQuantError("initial_diagonal expects tensor activation and weight peaks.")
    if activation_peaks.ndim != 1 or weight_peaks.ndim != 1:
        raise AffineQuantError("initial_diagonal peaks must be one-dimensional.")
    if activation_peaks.shape != weight_peaks.shape:
        raise AffineQuantError("initial_diagonal peaks must have identical shapes.")
    if activation_peaks.numel() == 0:
        raise AffineQuantError("initial_diagonal peaks must be non-empty.")
    if not bool(torch.isfinite(activation_peaks).all()) or not bool(torch.isfinite(weight_peaks).all()):
        raise AffineQuantError("initial_diagonal peaks contain non-finite values.")

    device = activation_peaks.device
    a = activation_peaks.detach().to(device=device, dtype=torch.float64).clamp(min=1e-5)
    w = weight_peaks.detach().to(device=device, dtype=torch.float64).clamp(min=1e-5)
    values = (a.pow(alpha) / w.pow(1.0 - alpha)).clamp(min=float(min_scale))
    if not bool(torch.isfinite(values).all()):
        raise AffineQuantError("initial_diagonal produced non-finite scales.")
    return values.to(dtype=torch.float32)


def _band_mask(width: int, *, epoch: int, epochs: int, stability_factor: float) -> torch.Tensor:
    if epochs <= 1:
        band = width - 1
    else:
        band = int(math.floor((width - 1) * epoch / (epochs - 1)))
    mask = torch.zeros((width, width), dtype=torch.float32)
    for row in range(width):
        start = max(0, row - band)
        stop = min(width, row + band + 1)
        mask[row, start:stop] = stability_factor
        mask[row, row] = 1.0
    return mask


def gradual_mask(
    width: int,
    *,
    epoch: int,
    epochs: int,
    stability_factor: float = 1.0,
    block_size: Optional[int] = None,
) -> torch.Tensor:
    """Build the gradual band mask used while optimizing the transform."""

    if not _is_int(width) or width <= 0:
        raise AffineQuantError(f"A gradual mask width must be positive, got {width!r}.")
    if not _is_int(epochs) or epochs <= 0:
        raise AffineQuantError(f"A gradual mask needs epochs >= 1, got {epochs!r}.")
    if not _is_int(epoch) or epoch < 0 or epoch >= epochs:
        raise AffineQuantError(f"A gradual mask epoch must lie in [0, {epochs}), got {epoch!r}.")
    stability_factor = _validate_stability_factor(stability_factor)

    if block_size is not None:
        if not _is_int(block_size) or block_size <= 0:
            raise AffineQuantError(f"A gradual mask block_size must be a positive integer, got {block_size!r}.")
        if width % block_size != 0:
            raise AffineQuantError(f"A gradual mask block_size {block_size} must divide width {width}.")
        block_width = block_size
    else:
        block_width = width

    block_mask = _band_mask(block_width, epoch=epoch, epochs=epochs, stability_factor=stability_factor)
    if block_size is None:
        return block_mask
    mask = torch.zeros((width, width), dtype=torch.float32)
    for start in range(0, width, block_size):
        mask[start : start + block_size, start : start + block_size] = block_mask
    return mask


# ---------------------------------------------------------------------------
# Transform helpers


def _square_matrix(matrix: Any, *, name: str = "matrix") -> torch.Tensor:
    if not torch.is_tensor(matrix):
        raise AffineQuantError(f"{name} must be a torch.Tensor.")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise AffineQuantError(f"{name} must be a non-empty square matrix, got shape {tuple(matrix.shape)}.")
    if not matrix.is_floating_point():
        raise AffineQuantError(f"{name} must be a floating tensor.")
    return matrix


def _transform_values(matrix: Any, *, name: str = "matrix") -> torch.Tensor:
    if not torch.is_tensor(matrix):
        raise AffineQuantError(f"{name} must be a torch.Tensor.")
    if matrix.ndim == 1:
        if matrix.numel() == 0:
            raise AffineQuantError(f"{name} must be non-empty.")
    elif matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] and matrix.shape[0] > 0:
        pass
    else:
        raise AffineQuantError(
            f"{name} must be a non-empty square matrix or diagonal vector, got shape {tuple(matrix.shape)}."
        )
    if not matrix.is_floating_point():
        raise AffineQuantError(f"{name} must be a floating tensor.")
    return matrix


def _row_sum_norm(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.abs().sum(dim=1).max()


def inverse_diagnostics(matrix: torch.Tensor) -> Dict[str, Any]:
    """Report row margin, infinity-norm condition number and inverse residual."""

    matrix = _transform_values(matrix, name="matrix")
    work = matrix.detach().to(dtype=torch.float64)
    if work.ndim == 1:
        absolute = work.abs()
        margin = float(absolute.min().item())
        if not bool(torch.isfinite(work).all()):
            return {
                "min_row_margin": float("nan"),
                "condition_number": float("inf"),
                "residual_inf": float("inf"),
                "finite": False,
                "invertible": False,
            }
        if bool((absolute == 0).any()):
            return {
                "min_row_margin": margin,
                "condition_number": float("inf"),
                "residual_inf": float("inf"),
                "finite": False,
                "invertible": False,
            }
        inverse = torch.reciprocal(work)
        residual = float((inverse * work - 1.0).abs().max().item())
        norm_a = float(absolute.max().item())
        norm_inv = float(inverse.abs().max().item())
        condition = norm_a * norm_inv if math.isfinite(norm_a) and math.isfinite(norm_inv) else float("inf")
        finite = math.isfinite(margin) and math.isfinite(residual) and math.isfinite(condition)
        invertible = bool(finite and residual <= _INVERTIBLE_RESIDUAL)
        return {
            "min_row_margin": margin,
            "condition_number": float(condition),
            "residual_inf": residual,
            "finite": bool(finite),
            "invertible": invertible,
        }
    if not bool(torch.isfinite(work).all()):
        return {
            "min_row_margin": float("nan"),
            "condition_number": float("inf"),
            "residual_inf": float("inf"),
            "finite": False,
            "invertible": False,
        }

    diagonal = work.diagonal().abs()
    off_diagonal = work.abs().sum(dim=1) - diagonal
    margin = float((diagonal - off_diagonal).min().item())

    try:
        inverse = torch.linalg.inv(work)
    except Exception:
        return {
            "min_row_margin": margin,
            "condition_number": float("inf"),
            "residual_inf": float("inf"),
            "finite": False,
            "invertible": False,
        }
    if not bool(torch.isfinite(inverse).all()):
        return {
            "min_row_margin": margin,
            "condition_number": float("inf"),
            "residual_inf": float("inf"),
            "finite": False,
            "invertible": False,
        }

    identity = torch.eye(work.shape[0], dtype=work.dtype, device=work.device)
    residual = float(_row_sum_norm(inverse @ work - identity).item())
    norm_a = float(_row_sum_norm(work).item())
    norm_inv = float(_row_sum_norm(inverse).item())
    condition = norm_a * norm_inv if math.isfinite(norm_a) and math.isfinite(norm_inv) else float("inf")
    finite = math.isfinite(margin) and math.isfinite(residual) and math.isfinite(condition)
    invertible = bool(finite and residual <= _INVERTIBLE_RESIDUAL)
    return {
        "min_row_margin": margin,
        "condition_number": float(condition),
        "residual_inf": residual,
        "finite": bool(finite),
        "invertible": invertible,
    }


def invert_transform(matrix: torch.Tensor, *, residual_tol: float = 1e-9) -> torch.Tensor:
    """Invert a square or diagonal transform in FP64 and return the FP32 inverse."""

    matrix = _transform_values(matrix, name="matrix")
    if isinstance(residual_tol, bool) or not isinstance(residual_tol, (int, float)):
        raise AffineQuantError("residual_tol must be a finite positive number.")
    residual_tol = float(residual_tol)
    if not math.isfinite(residual_tol) or residual_tol <= 0.0:
        raise AffineQuantError(f"residual_tol must be finite and positive, got {residual_tol!r}.")

    work = matrix.detach().to(dtype=torch.float64)
    if not bool(torch.isfinite(work).all()):
        raise AffineQuantError("AffineQuant transform matrix contains non-finite values.")
    if work.ndim == 1:
        if bool((work == 0).any()):
            raise AffineQuantError("AffineQuant transform matrix is singular.")
        inverse = torch.reciprocal(work)
        residual = (inverse * work - 1.0).abs().max()
        if not bool(torch.isfinite(residual)) or float(residual.item()) > residual_tol:
            raise AffineQuantError(
                f"AffineQuant inverse residual {float(residual.item()):.3e} exceeds tolerance {residual_tol:.3e}."
            )
        return inverse.to(dtype=torch.float32).detach()
    try:
        inverse = torch.linalg.inv(work)
    except Exception as exc:
        raise AffineQuantError("AffineQuant transform matrix is singular.") from exc
    if not bool(torch.isfinite(inverse).all()):
        raise AffineQuantError("AffineQuant transform inverse is not finite.")

    identity = torch.eye(work.shape[0], dtype=torch.float64, device=work.device)
    residual = _row_sum_norm(inverse @ work - identity)
    if not bool(torch.isfinite(residual)) or float(residual.item()) > residual_tol:
        raise AffineQuantError(
            f"AffineQuant inverse residual {float(residual.item()):.3e} exceeds tolerance {residual_tol:.3e}."
        )
    return inverse.to(dtype=torch.float32).detach()


def transform_weight(weight: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Return the transformed weight ``weight @ matrix.T`` or column scaling."""

    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise AffineQuantError("transform_weight expects a 2D weight tensor.")
    matrix = _transform_values(matrix, name="matrix")
    width = matrix.shape[0]
    if weight.shape[1] != width:
        raise AffineQuantError(
            f"transform_weight shape mismatch: weight {tuple(weight.shape)}, matrix {tuple(matrix.shape)}."
        )
    dtype = torch.promote_types(weight.dtype, matrix.dtype)
    if matrix.ndim == 1:
        return weight.to(dtype=dtype) * matrix.to(dtype=dtype).unsqueeze(0)
    return torch.matmul(weight.to(dtype=dtype), matrix.to(dtype=dtype).transpose(0, 1))


def transform_activation(x: torch.Tensor, inverse: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Apply ``(x - shift) @ inverse`` or diagonal column scaling."""

    if not torch.is_tensor(x) or x.ndim < 1:
        raise AffineQuantError("transform_activation expects a tensor activation.")
    inverse = _transform_values(inverse, name="inverse")
    width = inverse.shape[0]
    if x.shape[-1] != width:
        raise AffineQuantError(
            f"transform_activation input width {x.shape[-1]} does not match inverse size {width}."
        )
    if not torch.is_tensor(shift) or shift.shape[-1] != width:
        raise AffineQuantError(f"transform_activation shift must end in {width} elements.")
    dtype = torch.promote_types(x.dtype, inverse.dtype)
    dtype = torch.promote_types(dtype, shift.dtype)
    shifted = x.to(dtype=dtype) - shift.to(dtype=dtype)
    if inverse.ndim == 1:
        return shifted * inverse.to(dtype=dtype)
    return torch.matmul(
        shifted,
        inverse.to(dtype=dtype),
    )


def fold_bias(bias: Optional[torch.Tensor], weight: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Fold the translation into the linear bias as ``bias + shift @ weight.T``."""

    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise AffineQuantError("fold_bias expects a 2D weight tensor.")
    if not torch.is_tensor(shift) or shift.shape[-1] != weight.shape[1]:
        raise AffineQuantError(f"fold_bias shift must end in {weight.shape[1]} elements.")
    dtype = torch.promote_types(weight.dtype, shift.dtype)
    if bias is not None:
        if not torch.is_tensor(bias) or bias.shape != (weight.shape[0],):
            raise AffineQuantError(f"fold_bias bias must have shape ({weight.shape[0]},).")
        dtype = torch.promote_types(dtype, bias.dtype)
        base = bias.to(dtype=dtype)
    else:
        base = None
    with fp32_epilogue_context(weight.device.type):
        extra = torch.matmul(shift.to(dtype=dtype), weight.to(dtype=dtype).transpose(0, 1))
        return extra if base is None else base + extra


# ---------------------------------------------------------------------------
# Grid encoding


def fit_group_grid(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    sym: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(scales, zeros, decoded)`` for a FP32 training grid."""

    weight = _validate_tensor_weight(weight, name="weight")
    bits = _validate_bits(bits)
    group_size = _validate_group_size(group_size)
    if not isinstance(sym, bool):
        raise AffineQuantError(f"sym must be a bool, got {sym!r}.")
    _ensure_finite_tensor(weight, name="weight")

    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    groups = _group_count(columns, group_size)
    scale_out = torch.empty((rows, groups), dtype=torch.float32, device=weight.device)
    zero_out = torch.empty((rows, groups), dtype=torch.float32, device=weight.device)
    decoded_out = torch.empty((rows, columns), dtype=torch.float32, device=weight.device)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    with torch.no_grad():
        for start_row in range(0, rows, rows_per_chunk):
            stop_row = min(start_row + rows_per_chunk, rows)
            work = weight[start_row:stop_row].detach().to(dtype=torch.float64)
            scale, zero = _grid_params(work, bits=bits, group_size=group_size, sym=sym)
            decoded = _quantize_with_grid(
                work,
                scale,
                zero,
                bits=bits,
                group_size=group_size,
                learn=False,
            )
            scale = scale.to(dtype=torch.float32)
            zero = zero.to(dtype=torch.float32)
            decoded = decoded.to(dtype=torch.float32)
            if not (
                bool(torch.isfinite(scale).all())
                and bool(torch.isfinite(zero).all())
                and bool(torch.isfinite(decoded).all())
            ):
                raise AffineQuantError("AffineQuant grid does not fit in float32.")
            scale_out[start_row:stop_row] = scale
            zero_out[start_row:stop_row] = zero
            decoded_out[start_row:stop_row] = decoded
            del work, scale, zero, decoded
    return scale_out.detach(), zero_out.detach(), decoded_out.detach()


def _fake_quantize_chunk(
    work: torch.Tensor,
    scale_groups: torch.Tensor,
    zero_groups: torch.Tensor,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    return _quantize_with_grid(
        work,
        scale_groups,
        zero_groups,
        bits=bits,
        group_size=group_size,
        learn=True,
    )


def _weight_group_bounds(
    weight: torch.Tensor,
    *,
    group_size: int,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-row group bounds in bounded row chunks."""

    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    groups = _group_count(columns, group_size)
    raw_min = torch.empty((rows, groups), dtype=dtype, device=weight.device)
    raw_max = torch.empty((rows, groups), dtype=dtype, device=weight.device)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    with torch.no_grad():
        for start_row in range(0, rows, rows_per_chunk):
            stop_row = min(start_row + rows_per_chunk, rows)
            work = weight[start_row:stop_row].to(dtype=dtype)
            low, high = _group_min_max(work, group_size)
            raw_min[start_row:stop_row] = low
            raw_max[start_row:stop_row] = high
    return raw_min, raw_max


def _scaled_bounds(
    raw_min: torch.Tensor,
    raw_max: torch.Tensor,
    *,
    low_factor: Optional[torch.Tensor],
    up_factor: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    grid_min = raw_min.detach()
    grid_max = raw_max.detach()
    low_scaled = grid_min * torch.sigmoid(low_factor) if low_factor is not None else grid_min
    high_scaled = grid_max * torch.sigmoid(up_factor) if up_factor is not None else grid_max
    return low_scaled, high_scaled


def fake_quantize_weight(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    sym: bool,
    low_factor: Optional[torch.Tensor] = None,
    up_factor: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable straight-through fake quantization on the group grid."""

    weight = _validate_tensor_weight(weight, name="weight")
    bits = _validate_bits(bits)
    group_size = _validate_group_size(group_size)
    if not isinstance(sym, bool):
        raise AffineQuantError(f"sym must be a bool, got {sym!r}.")
    _ensure_finite_tensor(weight, name="weight")

    output_dtype = weight.dtype
    work_dtype = torch.float64 if output_dtype == torch.float64 else torch.float32
    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    device = weight.device
    groups = _group_count(columns, group_size)
    raw_min, raw_max = _weight_group_bounds(weight, group_size=group_size, dtype=work_dtype)
    low_full = (
        _prepare_factor(low_factor, (rows, groups), dtype=work_dtype, device=device, name="low_factor")
        if low_factor is not None
        else None
    )
    up_full = (
        _prepare_factor(up_factor, (rows, groups), dtype=work_dtype, device=device, name="up_factor")
        if up_factor is not None
        else None
    )
    low_scaled, high_scaled = _scaled_bounds(
        raw_min,
        raw_max,
        low_factor=low_full,
        up_factor=up_full,
    )
    scale_groups, zero_groups = _grid_params_from_bounds(
        low_scaled,
        high_scaled,
        bits=bits,
        sym=sym,
    )
    del raw_min, raw_max, low_scaled, high_scaled
    result = torch.empty((rows, columns), dtype=output_dtype, device=device)
    needs_grad = torch.is_grad_enabled() and (weight.requires_grad or scale_groups.requires_grad)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        work = weight[start_row:stop_row].to(dtype=work_dtype)
        if not bool(torch.isfinite(work).all()):
            raise AffineQuantError("AffineQuant weight overflows the working precision.")
        scale_slice = scale_groups[start_row:stop_row]
        zero_slice = zero_groups[start_row:stop_row]
        if needs_grad:
            decoded = _checkpoint(
                _fake_quantize_chunk,
                work,
                scale_slice,
                zero_slice,
                bits,
                group_size,
                use_reentrant=False,
            )
        else:
            decoded = _fake_quantize_chunk(work, scale_slice, zero_slice, bits, group_size)
        result[start_row:stop_row] = decoded.to(dtype=output_dtype)
        del work, scale_slice, zero_slice, decoded
    return result


# ---------------------------------------------------------------------------
# Block trainer


def _module_device(module: nn.Module) -> torch.device:
    for parameter in module.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    for buffer in module.buffers():
        if buffer.device.type != "meta":
            return buffer.device
    return torch.device("cpu")


def _source_out_in_weight(source: nn.Module) -> torch.Tensor:
    weight = getattr(source, "weight", None)
    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise AffineQuantError("AffineQuant target module must expose a 2D weight.")
    class_name = type(source).__name__.lower()
    if "conv1d" in class_name:
        weight = weight.transpose(0, 1)
    in_features = getattr(source, "in_features", None)
    out_features = getattr(source, "out_features", None)
    if in_features is not None and out_features is not None:
        if tuple(weight.shape) != (int(out_features), int(in_features)):
            raise AffineQuantError("AffineQuant target weight shape does not match its linear attributes.")
    return weight.detach()


def _source_in_features(source: nn.Module) -> int:
    weight = getattr(source, "weight", None)
    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise AffineQuantError("AffineQuant target module must expose a 2D weight.")
    class_name = type(source).__name__.lower()
    in_features = getattr(source, "in_features", None)
    if in_features is not None:
        return int(in_features)
    if "conv1d" in class_name:
        return int(weight.shape[0])
    return int(weight.shape[1])


def _replace_submodule(root: nn.Module, name: str, replacement: nn.Module) -> None:
    if "." in name:
        parent_name, child_name = name.rsplit(".", 1)
        parent = root.get_submodule(parent_name)
    else:
        parent = root
        child_name = name
    if child_name not in parent._modules:
        raise AffineQuantError(f"Cannot replace non-module target `{name}`.")
    parent._modules[child_name] = replacement


def _first_tensor_output(value: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(value):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _first_tensor_output(item)
            if found is not None:
                return found
        return None
    if isinstance(value, dict):
        for item in value.values():
            found = _first_tensor_output(item)
            if found is not None:
                return found
        return None
    return None


def _prepare_tensor_for_block(value: Any, device: torch.device, *, target: bool = False) -> Any:
    if torch.is_tensor(value):
        if value.is_floating_point() or target:
            return value.detach().clone().to(device=device, dtype=torch.float32)
        return value.detach().clone().to(device=device)
    raise AffineQuantError("AffineQuant trainer batch entries must be tensors.")


def _prepare_kwargs_value(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        if value.is_floating_point():
            return value.detach().clone().to(device=device, dtype=torch.float32)
        return value.detach().clone().to(device=device)
    if isinstance(value, dict):
        return {key: _prepare_kwargs_value(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_prepare_kwargs_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_prepare_kwargs_value(item, device) for item in value)
    return value


def _batch_args(batch: Any) -> List[torch.Tensor]:
    if torch.is_tensor(batch):
        return [batch]
    if isinstance(batch, (list, tuple)):
        if not batch:
            raise AffineQuantError("AffineQuant trainer batch must contain at least one tensor.")
        if not all(torch.is_tensor(item) for item in batch):
            raise AffineQuantError("AffineQuant batch entries must be tensors.")
        return list(batch)
    raise AffineQuantError("AffineQuant batch must be a tensor or a list/tuple of tensors.")


def _batch_sequence(value: Any, *, name: str) -> List[Any]:
    if torch.is_tensor(value):
        return [value]
    if isinstance(value, (list, tuple)):
        if not value:
            raise AffineQuantError(f"AffineQuant {name} must be non-empty.")
        return list(value)
    raise AffineQuantError(f"AffineQuant {name} must be a sequence of batches.")


def _prepare_target_structure(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.detach().clone().to(device=device, dtype=torch.float32)
    if isinstance(value, (list, tuple)):
        prepared = [_prepare_target_structure(item, device) for item in value]
        return tuple(prepared) if isinstance(value, tuple) else prepared
    if isinstance(value, dict):
        return {key: _prepare_target_structure(item, device) for key, item in value.items()}
    return value


class _AffineQuantLinear(nn.Module):
    """Trainable affine transform + fake-quant wrapper around one projection."""

    def __init__(
        self,
        source: nn.Module,
        *,
        spec: AffineQuantTargetSpec,
        initial_diagonal: torch.Tensor,
        device: torch.device,
    ):
        super().__init__()
        source_weight = _source_out_in_weight(source)
        weight = source_weight.to(device=device, dtype=torch.float32).detach().clone()
        bias = getattr(source, "bias", None)
        if bias is not None:
            if not torch.is_tensor(bias) or bias.ndim != 1:
                raise AffineQuantError("AffineQuant source bias must be 1D.")
            bias = bias.to(device=device, dtype=torch.float32).detach().clone()
        else:
            bias = None

        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.register_buffer(
            "mask",
            torch.eye(self.in_features, dtype=torch.float32, device=device),
            persistent=False,
        )

        self.bits = int(spec.bits)
        self.group_size = int(spec.group_size)
        self.sym = bool(spec.sym)
        self.use_matrix = bool(spec.use_matrix)
        self.use_shift = bool(spec.use_shift)
        self.use_lwc = bool(spec.lwc)
        self.groups = _group_count(self.in_features, self.group_size)

        diag = initial_diagonal.to(device=device, dtype=torch.float32).clone()
        if self.use_matrix:
            self.A = nn.Parameter(torch.diag(diag))
        else:
            self.a_diag = nn.Parameter(diag)

        if self.use_shift:
            self.shift = nn.Parameter(torch.zeros(self.in_features, dtype=torch.float32, device=device))
        else:
            self.register_buffer(
                "shift",
                torch.zeros(self.in_features, dtype=torch.float32, device=device),
                persistent=False,
            )

        if self.use_lwc:
            self.low_factor = nn.Parameter(
                torch.full(
                    (self.out_features, self.groups),
                    4.0,
                    dtype=torch.float32,
                    device=device,
                )
            )
            self.up_factor = nn.Parameter(
                torch.full(
                    (self.out_features, self.groups),
                    4.0,
                    dtype=torch.float32,
                    device=device,
                )
            )
        else:
            self.low_factor = None
            self.up_factor = None

    def trainable_parameters(
        self,
    ) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        transform = [self.A if self.use_matrix else self.a_diag]
        if self.use_shift:
            transform.append(self.shift)
        lwc = [self.low_factor, self.up_factor] if self.use_lwc else []
        return transform, lwc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        work = x.to(dtype=torch.float32)
        weight = self.weight
        bias = self.bias
        shift = self.shift

        if self.use_matrix:
            effective = self.A * self.mask
            transformed = torch.matmul(weight, effective.transpose(0, 1))
            inverse = torch.linalg.inv(effective)
            z = torch.matmul(work - shift, inverse)
        else:
            effective_diag = self.a_diag * self.mask.diagonal()
            transformed = weight * effective_diag.unsqueeze(0)
            z = (work - shift) * torch.reciprocal(effective_diag)

        quantized = fake_quantize_weight(
            transformed,
            bits=self.bits,
            group_size=self.group_size,
            sym=self.sym,
            low_factor=self.low_factor,
            up_factor=self.up_factor,
        )
        if bias is None:
            folded = shift @ weight.T if self.use_shift else None
        else:
            folded = bias + shift @ weight.T
        out = F.linear(z, quantized, folded)
        return out.to(dtype=input_dtype) if out.dtype != input_dtype else out


class AffineQuantBlockTrainer:
    """Learn a per-projection affine transform against dense block outputs."""

    def __init__(
        self,
        pristine_block: nn.Module,
        targets: Sequence[AffineQuantTargetSpec],
        *,
        activation_peaks: Mapping[str, torch.Tensor],
        weight_peaks: Mapping[str, torch.Tensor],
        alpha: float = 0.5,
        stability_factor: float = 1.0,
    ):
        with torch.inference_mode(False):
            self._setup(
                pristine_block,
                targets,
                activation_peaks=activation_peaks,
                weight_peaks=weight_peaks,
                alpha=alpha,
                stability_factor=stability_factor,
            )

    def _setup(
        self,
        pristine_block: nn.Module,
        targets: Sequence[AffineQuantTargetSpec],
        *,
        activation_peaks: Mapping[str, torch.Tensor],
        weight_peaks: Mapping[str, torch.Tensor],
        alpha: float,
        stability_factor: float,
    ) -> None:
        if not isinstance(pristine_block, nn.Module):
            raise AffineQuantError("AffineQuant pristine_block must be a torch module.")
        if isinstance(targets, AffineQuantTargetSpec) or not isinstance(targets, Sequence) or len(targets) == 0:
            raise AffineQuantError("AffineQuant targets must be a non-empty sequence.")
        alpha = _validate_alpha(alpha)
        stability_factor = _validate_stability_factor(stability_factor)
        self.pristine_block = pristine_block
        self.specs = list(targets)
        self.alpha = alpha
        self.stability_factor = stability_factor
        self._device = _module_device(pristine_block)

        names = [spec.name for spec in self.specs]
        if len(set(names)) != len(names):
            raise AffineQuantError("AffineQuant target names must be unique.")

        self.working_block = copy.deepcopy(pristine_block)
        self.working_block = self.working_block.to(device=self._device, dtype=torch.float32)
        self.working_block.train(pristine_block.training)
        self._wrappers: Dict[str, _AffineQuantLinear] = {}

        for spec in self.specs:
            if not isinstance(spec, AffineQuantTargetSpec):
                raise AffineQuantError("AffineQuant targets must be AffineQuantTargetSpec entries.")
            bits = _validate_bits(spec.bits)
            group_size = _validate_group_size(spec.group_size)
            if not isinstance(spec.sym, bool):
                raise AffineQuantError("AffineQuant sym must be a bool.")
            if not all(isinstance(flag, bool) for flag in (spec.use_matrix, spec.use_shift, spec.lwc)):
                raise AffineQuantError("AffineQuant flags must be booleans.")
            try:
                source = pristine_block.get_submodule(spec.name)
            except AttributeError as exc:
                raise AffineQuantError(f"AffineQuant target `{spec.name}` does not exist.") from exc
            in_features = _source_in_features(source)
            if spec.mask_block_size is not None:
                if not _is_int(spec.mask_block_size) or spec.mask_block_size <= 0:
                    raise AffineQuantError("AffineQuant mask_block_size must be a positive integer.")
                if in_features % spec.mask_block_size != 0:
                    raise AffineQuantError(
                        f"AffineQuant mask_block_size {spec.mask_block_size} must "
                        f"divide target input width {in_features}."
                    )
            if spec.name not in activation_peaks or spec.name not in weight_peaks:
                raise AffineQuantError(f"AffineQuant missing activation or weight peaks for target `{spec.name}`.")
            act = activation_peaks[spec.name]
            wgt = weight_peaks[spec.name]
            if not torch.is_tensor(act) or not torch.is_tensor(wgt):
                raise AffineQuantError("AffineQuant peaks must be tensors.")
            if act.ndim != 1 or wgt.ndim != 1 or act.numel() != in_features or wgt.numel() != in_features:
                raise AffineQuantError(f"AffineQuant peaks for `{spec.name}` must have {in_features} entries.")
            init = initial_diagonal(act, wgt, alpha=alpha)
            normalized = AffineQuantTargetSpec(
                name=spec.name,
                bits=bits,
                group_size=group_size,
                sym=bool(spec.sym),
                use_matrix=bool(spec.use_matrix),
                use_shift=bool(spec.use_shift),
                lwc=bool(spec.lwc),
                mask_block_size=spec.mask_block_size,
            )
            wrapper = _AffineQuantLinear(
                source,
                spec=normalized,
                initial_diagonal=init,
                device=self._device,
            )
            _replace_submodule(self.working_block, spec.name, wrapper)
            self._wrappers[spec.name] = wrapper

        target_param_ids = set()
        for wrapper in self._wrappers.values():
            transform, lwc = wrapper.trainable_parameters()
            for parameter in transform + lwc:
                target_param_ids.add(id(parameter))
        for parameter in self.working_block.parameters():
            if id(parameter) not in target_param_ids:
                parameter.requires_grad_(False)

    def _set_masks(
        self,
        specs: Sequence[AffineQuantTargetSpec],
        *,
        epoch: int,
        epochs: int,
    ) -> None:
        for spec in specs:
            wrapper = self._wrappers[spec.name]
            mask = gradual_mask(
                wrapper.in_features,
                epoch=epoch,
                epochs=epochs,
                stability_factor=self.stability_factor,
                block_size=spec.mask_block_size,
            )
            wrapper.mask = mask.to(device=self._device, dtype=torch.float32)

    def _forward_loss(
        self,
        args: List[torch.Tensor],
        kwargs: Dict[str, Any],
        target: Any,
        clean_args: Optional[List[torch.Tensor]] = None,
        clean_target: Any = None,
    ) -> torch.Tensor:
        output = _first_tensor_output(self.working_block(*args, **kwargs))
        target_tensor = _first_tensor_output(target)
        if output is None or target_tensor is None:
            raise AffineQuantError("AffineQuant block forward and target must expose a tensor.")
        if tuple(output.shape) != tuple(target_tensor.shape):
            raise AffineQuantError("AffineQuant block output shape does not match the teacher target shape.")
        loss = F.mse_loss(output, target_tensor, reduction="mean")
        if clean_args is not None and clean_target is not None:
            clean_output = _first_tensor_output(self.working_block(*clean_args, **kwargs))
            clean_target_tensor = _first_tensor_output(clean_target)
            if clean_output is None or clean_target_tensor is None:
                raise AffineQuantError("AffineQuant clean block forward and target must expose a tensor.")
            if tuple(clean_output.shape) != tuple(clean_target_tensor.shape):
                raise AffineQuantError("AffineQuant clean output and target shapes differ.")
            loss = loss + F.mse_loss(clean_output, clean_target_tensor, reduction="mean")
        return loss

    def _prepare_inputs(self, value: Any, *, name: str, target: bool = False) -> List[Any]:
        sequence = _batch_sequence(value, name=name)
        prepared = []
        for item in sequence:
            if target:
                prepared.append(_prepare_target_structure(item, self._device))
            else:
                args = _batch_args(item)
                prepared.append([_prepare_tensor_for_block(arg, self._device, target=False) for arg in args])
        return prepared

    def _normalize_kwargs(self, value: Any, count: int) -> List[Dict[str, Any]]:
        if value is None:
            return [{} for _ in range(count)]
        if isinstance(value, Mapping):
            return [dict(value) for _ in range(count)]
        if isinstance(value, (list, tuple)):
            if len(value) != count:
                raise AffineQuantError(f"AffineQuant batch_kwargs length {len(value)} does not match {count} batches.")
            result = []
            for item in value:
                if not isinstance(item, Mapping):
                    raise AffineQuantError("AffineQuant batch_kwargs entries must be mappings.")
                result.append(dict(item))
            return result
        raise AffineQuantError("AffineQuant batch_kwargs must be a mapping or sequence of mappings.")

    def train(
        self,
        *,
        inputs: Any,
        targets: Any,
        clean_inputs: Any = None,
        clean_targets: Any = None,
        batch_kwargs: Any = None,
        epochs: int = 10,
        aug_loss: bool = False,
        micro_batch: int = 2,
        let_lr: float = 5e-3,
        lwc_lr: float = 1e-2,
        weight_decay: float = 0.0,
    ) -> Dict[str, AffineQuantTargetResult]:
        """Optimize all targets and return folded per-projection results."""

        with torch.inference_mode(False), fp32_epilogue_context(self._device.type):
            return self._train(
                inputs=inputs,
                targets=targets,
                clean_inputs=clean_inputs,
                clean_targets=clean_targets,
                batch_kwargs=batch_kwargs,
                epochs=epochs,
                aug_loss=aug_loss,
                micro_batch=micro_batch,
                let_lr=let_lr,
                lwc_lr=lwc_lr,
                weight_decay=weight_decay,
            )

    def _train(
        self,
        *,
        inputs: Any,
        targets: Any,
        clean_inputs: Any,
        clean_targets: Any,
        batch_kwargs: Any,
        epochs: int,
        aug_loss: bool,
        micro_batch: int,
        let_lr: float,
        lwc_lr: float,
        weight_decay: float,
    ) -> Dict[str, AffineQuantTargetResult]:
        if not _is_int(epochs) or epochs < 0:
            raise AffineQuantError("epochs must be a non-negative integer, got " + repr(epochs) + ".")
        if not _is_int(micro_batch) or micro_batch <= 0:
            raise AffineQuantError("micro_batch must be a positive integer, got " + repr(micro_batch) + ".")
        for name, value in (
            ("let_lr", let_lr),
            ("lwc_lr", lwc_lr),
            ("weight_decay", weight_decay),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise AffineQuantError(f"AffineQuant {name} must be a finite number.")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise AffineQuantError(f"AffineQuant {name} must be finite and non-negative.")
        let_lr = float(let_lr)
        lwc_lr = float(lwc_lr)
        weight_decay = float(weight_decay)

        input_batches = self._prepare_inputs(inputs, name="inputs")
        target_batches = self._prepare_inputs(targets, name="targets", target=True)
        if len(input_batches) != len(target_batches):
            raise AffineQuantError("AffineQuant inputs and targets must contain the same number of batches.")
        if len(input_batches) == 0:
            raise AffineQuantError("AffineQuant inputs must not be empty.")

        if bool(aug_loss) and (clean_inputs is None) != (clean_targets is None):
            raise AffineQuantError("AffineQuant augmented loss requires both clean_inputs and clean_targets.")
        use_aug = bool(aug_loss) and clean_inputs is not None and clean_targets is not None
        clean_input_batches = None
        clean_target_batches = None
        if use_aug:
            clean_input_batches = (
                input_batches if clean_inputs is inputs else self._prepare_inputs(clean_inputs, name="clean_inputs")
            )
            clean_target_batches = (
                target_batches
                if clean_targets is targets
                else self._prepare_inputs(clean_targets, name="clean_targets", target=True)
            )
            if len(clean_input_batches) != len(input_batches) or len(clean_target_batches) != len(input_batches):
                raise AffineQuantError("AffineQuant clean inputs/targets must match inputs length.")
        kwargs_list = self._normalize_kwargs(batch_kwargs, len(input_batches))
        kwargs_list = [
            {key: _prepare_kwargs_value(value, self._device) for key, value in kwargs.items()}
            for kwargs in kwargs_list
        ]

        transform_params: List[torch.nn.Parameter] = []
        lwc_params: List[torch.nn.Parameter] = []
        for spec in self.specs:
            wrapper = self._wrappers[spec.name]
            transform, lwc = wrapper.trainable_parameters()
            transform_params.extend(transform)
            lwc_params.extend(lwc)
        if not transform_params:
            raise AffineQuantError("AffineQuant trainer has no trainable transform parameters.")

        if epochs == 0:
            self._set_masks(self.specs, epoch=0, epochs=1)
            losses = []
            with torch.no_grad():
                for index in range(len(input_batches)):
                    losses.append(
                        self._forward_loss(
                            input_batches[index],
                            kwargs_list[index],
                            target_batches[index],
                            clean_input_batches[index] if use_aug else None,
                            clean_target_batches[index] if use_aug else None,
                        )
                    )
            final_loss = float(torch.stack(losses).mean().item())
            if not math.isfinite(final_loss):
                raise AffineQuantError("AffineQuant initial calibration loss is non-finite.")
        else:
            groups = [{"params": transform_params, "lr": let_lr}]
            if lwc_params:
                groups.append({"params": lwc_params, "lr": lwc_lr})
            optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
            final_loss = float("nan")
            with torch.enable_grad():
                for epoch in range(epochs):
                    self._set_masks(self.specs, epoch=epoch, epochs=epochs)
                    epoch_loss_sum = 0.0
                    epoch_batches = 0
                    for start in range(0, len(input_batches), micro_batch):
                        stop = min(start + micro_batch, len(input_batches))
                        optimizer.zero_grad(set_to_none=True)
                        batch_losses = []
                        for index in range(start, stop):
                            loss = self._forward_loss(
                                input_batches[index],
                                kwargs_list[index],
                                target_batches[index],
                                clean_input_batches[index] if use_aug else None,
                                clean_target_batches[index] if use_aug else None,
                            )
                            batch_losses.append(loss)
                        group_loss = torch.stack(batch_losses).mean()
                        if not bool(torch.isfinite(group_loss).all()):
                            raise AffineQuantError("AffineQuant training loss became non-finite.")
                        group_loss.backward()
                        optimizer.step()
                        epoch_loss_sum += float(group_loss.detach().item()) * len(batch_losses)
                        epoch_batches += len(batch_losses)
                    final_loss = epoch_loss_sum / max(1, epoch_batches)
                    if not math.isfinite(final_loss):
                        raise AffineQuantError("AffineQuant training loss became non-finite.")

        results: Dict[str, AffineQuantTargetResult] = {}
        for spec in self.specs:
            wrapper = self._wrappers[spec.name]
            mask = wrapper.mask.detach()
            if spec.use_matrix:
                transform = (wrapper.A.detach() * mask).to(dtype=torch.float32)
            else:
                transform = (wrapper.a_diag.detach() * mask.diagonal()).to(dtype=torch.float32)
            inverse = invert_transform(transform)
            source = self.pristine_block.get_submodule(spec.name)
            source_weight = _source_out_in_weight(source).to(device=self._device, dtype=torch.float32)
            source_bias = getattr(source, "bias", None)
            if source_bias is not None:
                source_bias = source_bias.detach().to(device=self._device, dtype=torch.float32)
            transformed_weight = transform_weight(source_weight, transform)
            clipping_bounds = None
            if spec.lwc:
                clipping_bounds = _grid_bounds(
                    transformed_weight,
                    group_size=spec.group_size,
                    low_factor=wrapper.low_factor.detach(),
                    up_factor=wrapper.up_factor.detach(),
                )
            shift = wrapper.shift.detach().to(dtype=torch.float32).clone()
            if source_bias is not None:
                folded_bias = fold_bias(source_bias, source_weight, shift)
            elif bool(torch.count_nonzero(shift).item()):
                folded_bias = fold_bias(None, source_weight, shift)
            else:
                folded_bias = None
            diagnostics = inverse_diagnostics(transform)
            diagnostics["loss"] = float(final_loss)
            diagnostics["nsamples"] = int(len(input_batches))
            diagnostics["alpha"] = float(self.alpha)
            diagnostics["stability_factor"] = float(self.stability_factor)
            diagnostics["epochs"] = int(epochs)
            results[spec.name] = AffineQuantTargetResult(
                name=spec.name,
                transform=transform.detach().clone(),
                inverse=inverse.detach().clone(),
                shift=shift.detach().clone(),
                transformed_weight=transformed_weight.detach().clone(),
                folded_bias=(folded_bias.detach().clone() if folded_bias is not None else None),
                stats=diagnostics,
                clipping_bounds=clipping_bounds,
            )
        return results


__all__ = [
    "AffineQuantBlockTrainer",
    "AffineQuantError",
    "AffineQuantTargetResult",
    "AffineQuantTargetSpec",
    "fake_quantize_weight",
    "fit_group_grid",
    "fold_bias",
    "gradual_mask",
    "initial_diagonal",
    "inverse_diagnostics",
    "invert_transform",
    "transform_activation",
    "transform_weight",
]
