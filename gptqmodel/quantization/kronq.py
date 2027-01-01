# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""KronQ (arXiv:2607.07964v2) clean-room Torch quantizer.

KronQ combines bidirectional incoherence processing (BiIP) on the input and
output Hessian factors with GPTAQ-style drift feedback in the working
coordinate frame.  The persisted ``kronq-v1`` layout stores low-bit codes,
per-row or per-group FP16 affine grids, folded FP16 input/output multipliers
and (for grouped grids) an int32 group map.  No dense weight is persisted.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.modules.conv import _ConvNd

from gptqmodel_torch.layout import is_transformers_conv1d

from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from .config import KronQConfig
from .gptaq import GPTAQ, NativeHessianGPTQ
from .gptq import (
    _dynamic_group_processing_blocks,
    native_correction_precision,
    recover_damped_hessian_factor,
)
from .kronq_codec import (
    KRONQ_LAYOUT_VERSION,
    decode_affine,
    pack_codes,
    recover_codes,
    validate_kronq_tensors,
)
from .rotation.hadamard_utils import matmul_hadU, matmul_hadUt


log = setup_logger()

_GRID_STEPS = 80
_GRID_NORM = 2.4
_GRID_DENOM = 100.0
_SCALE_FLOOR = 1e-8
_NORM_DENOM_FLOOR = 1e-12
# Bound the row chunk of the grid search so its two FP32 working planes stay
# small on large projections.  Rows are independent in every grid candidate.
_GRID_CHUNK_BYTES = 8 * 1024 * 1024
# Bound the row chunk of the post-solve decode/recover/effective verification.
_VERIFY_CHUNK_BYTES = 8 * 1024 * 1024
# Bound the row chunks used by the block feedback propagation and the
# descending-activation permutation.
_SOLVE_CHUNK_BYTES = 8 * 1024 * 1024
# Bound the row chunk of finiteness scans so no full-size comparison plane
# overlaps the solver's working tensors.
_CHECK_CHUNK_BYTES = 4 * 1024 * 1024


def _all_finite(tensor: torch.Tensor) -> bool:
    if tensor.numel() == 0:
        return True
    if tensor.ndim == 0:
        return bool(torch.isfinite(tensor))
    rows = int(tensor.shape[0])
    if rows <= 0:
        return True
    row_bytes = max(1, (tensor.numel() * tensor.element_size()) // rows)
    chunk_rows = max(1, min(rows, _CHECK_CHUNK_BYTES // row_bytes))
    for start in range(0, rows, chunk_rows):
        if not bool(torch.isfinite(tensor[start : start + chunk_rows]).all()):
            return False
    return True


def _column_sq_sum(
    matrix: torch.Tensor, dead: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Return ``(matrix * matrix).sum(dim=0)`` with bounded column chunks."""

    rows, columns = matrix.shape
    chunk_cols = max(
        1,
        min(
            columns,
            _CHECK_CHUNK_BYTES
            // max(1, rows * matrix.element_size()),
        ),
    )
    out = torch.empty(
        (columns,), dtype=matrix.dtype, device=matrix.device
    )
    for start in range(0, columns, chunk_cols):
        stop = min(columns, start + chunk_cols)
        part = matrix[:, start:stop]
        squared = part * part
        if dead is not None:
            squared[:, dead[start:stop]] = 0
        out[start:stop] = squared.sum(dim=0)
    return out


def _row_sq_sum(matrix: torch.Tensor) -> torch.Tensor:
    """Return ``(matrix * matrix).sum(dim=1)`` with bounded row chunks."""

    rows, columns = matrix.shape
    chunk_rows = max(
        1,
        min(
            rows,
            _CHECK_CHUNK_BYTES
            // max(1, columns * matrix.element_size()),
        ),
    )
    out = torch.empty((rows,), dtype=matrix.dtype, device=matrix.device)
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        part = matrix[start:stop]
        out[start:stop] = (part * part).sum(dim=1)
    return out


def _left_hadamard_columns(
    matrix: torch.Tensor, chunk_bytes: int = _VERIFY_CHUNK_BYTES
) -> None:
    """Apply the row-dimension Hadamard transform in bounded column chunks."""

    rows, columns = matrix.shape
    chunk_cols = max(
        1,
        min(
            columns,
            chunk_bytes // max(1, rows * matrix.element_size()),
        ),
    )
    for start in range(0, columns, chunk_cols):
        stop = min(columns, start + chunk_cols)
        part = matrix[:, start:stop]
        part.copy_(matmul_hadU(part.T).T)


def _write_effective(
    source: torch.Tensor,
    output_mul: torch.Tensor,
    input_mul: torch.Tensor,
    out: torch.Tensor,
    replay_dtype: torch.dtype,
    *,
    chunk_bytes: int = _VERIFY_CHUNK_BYTES,
) -> None:
    """Apply the folded multipliers and replay cast into ``out`` by columns."""

    rows, columns = source.shape
    chunk_cols = max(
        1,
        min(
            columns,
            chunk_bytes // max(1, rows * source.element_size()),
        ),
    )
    for start in range(0, columns, chunk_cols):
        stop = min(columns, start + chunk_cols)
        part = source[:, start:stop] * output_mul[:, None]
        part.mul_(input_mul[start:stop][None, :])
        if not _all_finite(part):
            raise KronQConfigError(
                "KronQ effective weight contains non-finite values."
            )
        part = part.to(dtype=replay_dtype)
        if not _all_finite(part):
            raise KronQConfigError(
                f"KronQ replay weight overflows `{replay_dtype}`."
            )
        out[:, start:stop].copy_(part)


def _preserve_working_precision(tensor_arg: str):
    """Use the device of the operand that determines where KronQ runs."""

    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            tensor = args[0] if args else kwargs.get(tensor_arg)
            device = tensor.device if isinstance(tensor, torch.Tensor) else None
            with native_correction_precision(device):
                return function(*args, **kwargs)

        return wrapped

    return decorate


class KronQConfigError(ValueError):
    """Explicit KronQ calibration, solver or persistence error."""


@dataclass
class BiIPResult:
    weight: torch.Tensor
    hessian: torch.Tensor
    drift: torch.Tensor
    gradient_cov: Optional[torch.Tensor]
    scale_in: torch.Tensor
    scale_out: torch.Tensor
    sign_in: torch.Tensor
    sign_out: torch.Tensor
    input_mul: torch.Tensor
    output_mul: torch.Tensor


@dataclass
class KronQWorkingResult:
    codes: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    gid: Optional[torch.Tensor]
    loss_sum: float
    stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KronQQuantResult:
    codes: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    gid: Optional[torch.Tensor]
    input_mul: torch.Tensor
    output_mul: torch.Tensor
    rotation: str
    quantized_weight: torch.Tensor
    in_features: int
    out_features: int
    bits: int
    group_size: int
    desc_act: bool
    stats: Dict[str, Any] = field(default_factory=dict)


def _validate_rotation(rotation: str) -> str:
    if rotation not in ("hadamard", "none"):
        raise KronQConfigError(
            f"KronQ rotation must be 'hadamard' or 'none', got {rotation!r}."
        )
    return rotation


def _validate_group_size(group_size) -> int:
    if group_size is None:
        return -1
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise KronQConfigError(
            f"KronQ group_size must be an integer, got {group_size!r}."
        )
    if group_size <= 0 and group_size != -1:
        raise KronQConfigError(
            f"KronQ group_size must be -1 or positive, got {group_size!r}."
        )
    return group_size


def _validate_bits(bits) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in (2, 4):
        raise KronQConfigError(f"KronQ bits must be 2 or 4, got {bits!r}.")
    return bits


def _validate_finite_tensor(tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise KronQConfigError(f"KronQ {name} must be a torch.Tensor.")
    if not tensor.is_floating_point():
        raise KronQConfigError(f"KronQ {name} must be a floating tensor.")
    if not _all_finite(tensor):
        raise KronQConfigError(f"KronQ {name} contains non-finite values.")


def _seed_for_side(seed: int, module_name: str, side: str) -> int:
    payload = f"{int(seed)}|{module_name}|{side}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little")


def _permute_square_chunked(
    matrix: torch.Tensor, perm: torch.Tensor, chunk_rows: int
) -> torch.Tensor:
    """Return ``matrix[perm][:, perm]`` with bounded row-chunk staging."""

    rows, columns = matrix.shape
    out = torch.empty(
        (rows, columns), dtype=matrix.dtype, device=matrix.device
    )
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        out[start:stop] = matrix.index_select(
            0, perm[start:stop]
        ).index_select(1, perm)
    return out


def kronq_signs(
    seed: int,
    module_name: str,
    in_features: int,
    out_features: int,
    *,
    dtype: torch.dtype = torch.float32,
    device=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Rademacher sign vectors for one module."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise KronQConfigError(
            f"KronQ seed must be a non-negative integer, got {seed!r}."
        )
    if not isinstance(module_name, str):
        raise KronQConfigError("KronQ module_name must be a string.")
    in_features = int(in_features)
    out_features = int(out_features)
    if in_features <= 0 or out_features <= 0:
        raise KronQConfigError("KronQ sign dimensions must be positive.")

    def draw(width: int, side: str) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_seed_for_side(seed, module_name, side))
        bits = torch.randint(
            0, 2, (width,), generator=generator, dtype=torch.int64
        )
        return bits.mul(2).sub(1).to(dtype=dtype, device=device)

    return draw(in_features, "in"), draw(out_features, "out")


@_preserve_working_precision("weight")
def biip_preprocess(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    drift: Optional[torch.Tensor],
    gradient_cov: Optional[torch.Tensor],
    *,
    rotation: str = "hadamard",
    sign_in: Optional[torch.Tensor] = None,
    sign_out: Optional[torch.Tensor] = None,
    return_gradient_cov: bool = False,
    _owned_weight: bool = False,
    _owned_hessian: bool = False,
    _owned_drift: bool = False,
) -> BiIPResult:
    """Apply dead-channel neutralization and bidirectional incoherence."""

    rotation = _validate_rotation(rotation)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise KronQConfigError("KronQ weight must be a two-dimensional tensor.")
    rows, columns = weight.shape
    if rows <= 0 or columns <= 0:
        raise KronQConfigError("KronQ weight must be non-empty.")
    _validate_finite_tensor(weight, "weight")
    if not isinstance(hessian, torch.Tensor) or tuple(hessian.shape) != (columns, columns):
        raise KronQConfigError(
            f"KronQ hessian must have shape {(columns, columns)}."
        )
    _validate_finite_tensor(hessian, "hessian")
    if hessian.device != weight.device:
        raise KronQConfigError("KronQ hessian must be on the same device as weight.")
    drift_missing = drift is None
    if drift_missing:
        drift = torch.zeros_like(hessian)
    elif not isinstance(drift, torch.Tensor) or tuple(drift.shape) != (columns, columns):
        raise KronQConfigError(
            f"KronQ drift must have shape {(columns, columns)}."
        )
    else:
        _validate_finite_tensor(drift, "drift")
        if drift.device != weight.device:
            raise KronQConfigError("KronQ drift must be on the same device as weight.")

    work_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    if any(
        tensor is not None and tensor.dtype == torch.float64
        for tensor in (hessian, drift, gradient_cov)
    ):
        work_dtype = torch.float64
    w = weight.to(dtype=work_dtype)
    h = hessian.to(dtype=work_dtype)
    c = drift.to(dtype=work_dtype)
    w_owned = _owned_weight or w is not weight
    h_owned = _owned_hessian or h is not hessian
    c_owned = _owned_drift or drift_missing or c is not drift
    g = None
    if gradient_cov is not None:
        if (
            not isinstance(gradient_cov, torch.Tensor)
            or gradient_cov.shape not in ((rows,), (rows, rows))
        ):
            raise KronQConfigError(
                f"KronQ gradient covariance must have shape {(rows,)} or {(rows, rows)}."
            )
        _validate_finite_tensor(gradient_cov, "gradient covariance")
        if gradient_cov.device != weight.device:
            raise KronQConfigError(
                "KronQ gradient covariance must be on the same device as weight."
            )
        g = gradient_cov.to(dtype=work_dtype)
        if return_gradient_cov and g.ndim != 2:
            raise KronQConfigError("KronQ rotating the gradient covariance requires a full matrix.")

    dead = torch.diagonal(h) == 0
    has_dead = bool(dead.any())
    if rotation == "none":
        if has_dead:
            if not h_owned:
                h = h.clone()
            if not w_owned:
                w = w.clone()
            if not c_owned:
                c = c.clone()
            h[dead, dead] = 1
            w[:, dead] = 0
            c[:, dead] = 0
        g_out = None
        if return_gradient_cov:
            if g is None:
                raise KronQConfigError(
                    "KronQ returning the gradient covariance requires a gradient covariance matrix."
                )
            g_out = g.clone()
        ones_in = torch.ones(columns, dtype=work_dtype, device=weight.device)
        ones_out = torch.ones(rows, dtype=work_dtype, device=weight.device)
        return BiIPResult(
            weight=w,
            hessian=h,
            drift=c,
            gradient_cov=g_out,
            scale_in=ones_in,
            scale_out=ones_out,
            sign_in=ones_in,
            sign_out=ones_out,
            input_mul=ones_in,
            output_mul=ones_out,
        )

    if g is None:
        raise KronQConfigError(
            "KronQ rotation='hadamard' requires a gradient covariance matrix."
        )
    if sign_in is None or sign_out is None:
        raise KronQConfigError(
            "KronQ hadamard rotation requires sign vectors."
        )
    if not isinstance(sign_in, torch.Tensor) or sign_in.shape != (columns,):
        raise KronQConfigError(
            f"KronQ sign_in must have shape {(columns,)}."
        )
    if not isinstance(sign_out, torch.Tensor) or sign_out.shape != (rows,):
        raise KronQConfigError(
            "KronQ sign_out has an invalid shape."
        )
    sign_in = sign_in.to(device=weight.device, dtype=work_dtype)
    sign_out = sign_out.to(device=weight.device, dtype=work_dtype)
    if not _all_finite(sign_in) or not _all_finite(sign_out):
        raise KronQConfigError(
            "KronQ sign vectors must be finite."
        )
    if not (
        bool((sign_in.abs() == 1).all()) and bool((sign_out.abs() == 1).all())
    ):
        raise KronQConfigError(
            "KronQ sign vectors must contain only +/-1."
        )

    # A dead channel's diagonal is neutralized to one before normalization.
    # The maximum absolute entry only needs the extrema, so no full-plane
    # absolute value copy is needed.  Owned operands are normalized in place;
    # borrowed operands get one new plane that the remaining stages update in
    # place.
    if has_dead and h_owned:
        h[dead, dead] = 1
    h_extreme = torch.maximum(h.amax(), -h.amin())
    if has_dead and not h_owned:
        h_extreme = torch.maximum(
            h_extreme,
            torch.ones((), dtype=work_dtype, device=weight.device),
        )
    h_max = h_extreme.clamp(min=_NORM_DENOM_FLOOR)
    if h_owned:
        h.div_(h_max)
    else:
        h = h / h_max
        if has_dead:
            h[dead, dead] = torch.ones(
                (), dtype=work_dtype, device=weight.device
            ) / h_max
    if c_owned:
        if has_dead:
            c[:, dead] = 0
        c.div_(h_max)
    else:
        c = c / h_max
        if has_dead:
            c[:, dead] = 0
    grad_diag = g if g.ndim == 1 else g.diagonal()
    dead_g = grad_diag == 0
    grad_diag = grad_diag.masked_fill(dead_g, 1)
    # A Gram is positive semidefinite, so its maximum absolute entry is
    # on the diagonal. The production solve consumes only these variances.
    g_max = grad_diag.max().clamp(min=_NORM_DENOM_FLOOR)

    diag_h = torch.diagonal(h).clamp(min=_SCALE_FLOOR)
    col_sq = _column_sq_sum(
        w, dead if has_dead else None
    ).clamp(min=_SCALE_FLOOR)
    scale_h = (diag_h / col_sq).sqrt().sqrt().clamp(min=_SCALE_FLOOR)
    if w_owned:
        w.mul_(scale_h[None, :])
    else:
        w = w * scale_h[None, :]
    if has_dead:
        w[:, dead] = 0
    h.div_(scale_h[None, :]).div_(scale_h[:, None])
    c.div_(scale_h[None, :]).div_(scale_h[:, None])

    diag_g = (grad_diag / g_max).clamp(min=_SCALE_FLOOR)
    row_sq = _row_sq_sum(w).clamp(min=_SCALE_FLOOR)
    scale_g = (diag_g / row_sq).sqrt().sqrt().clamp(min=_SCALE_FLOOR)
    w.mul_(scale_g[:, None])

    if not (
        _all_finite(w)
        and _all_finite(h)
        and _all_finite(c)
        and _all_finite(scale_g)
    ):
        raise KronQConfigError(
            "BiIP produced non-finite working statistics."
        )

    # Each transform consumes its owned input buffer before allocating the
    # next pass, so only two full-size planes overlap at a time.
    w.mul_(sign_out[:, None]).mul_(sign_in[None, :])
    w = matmul_hadUt(w.T).T
    w = matmul_hadUt(w)
    h.mul_(sign_in[:, None]).mul_(sign_in[None, :])
    h = matmul_hadUt(h.T).T
    h = matmul_hadUt(h)
    h = torch.add(h, h.T)
    h.div_(2)
    c.mul_(sign_in[:, None]).mul_(sign_in[None, :])
    c = matmul_hadUt(c.T).T
    c = matmul_hadUt(c)
    g_rot = None
    if return_gradient_cov:
        g_rot = g / g_max
        g_rot.div_(scale_g[None, :]).div_(scale_g[:, None])
        g_rot.mul_(sign_out[:, None]).mul_(sign_out[None, :])
        g_rot = matmul_hadUt(g_rot.T).T
        g_rot = matmul_hadUt(g_rot)
        g_rot = torch.add(g_rot, g_rot.T)
        g_rot.div_(2)

    input_mul = sign_in / scale_h
    output_mul = sign_out / scale_g
    return BiIPResult(
        weight=w,
        hessian=h,
        drift=c,
        gradient_cov=g_rot,
        scale_in=scale_h,
        scale_out=scale_g,
        sign_in=sign_in,
        sign_out=sign_out,
        input_mul=input_mul,
        output_mul=output_mul,
    )


@_preserve_working_precision("working_weight")
def kronq_effective_weight(
    working_weight: torch.Tensor,
    input_mul: torch.Tensor,
    output_mul: torch.Tensor,
    *,
    rotation: str = "hadamard",
) -> torch.Tensor:
    """Dense weight in the original frame that the forward applies."""

    rotation = _validate_rotation(rotation)
    if not isinstance(working_weight, torch.Tensor) or working_weight.ndim != 2:
        raise KronQConfigError("KronQ working weight must be a two-dimensional tensor.")
    rows, columns = working_weight.shape
    dtype = torch.float64 if working_weight.dtype == torch.float64 else torch.float32
    w = working_weight.to(dtype=dtype)
    input_mul = input_mul.to(device=w.device, dtype=dtype)
    output_mul = output_mul.to(device=w.device, dtype=dtype)
    if input_mul.shape != (columns,) or output_mul.shape != (rows,):
        raise KronQConfigError("KronQ multiplier shapes do not match the working weight.")
    if rotation == "hadamard":
        w = matmul_hadU(matmul_hadU(w).T).T
    return w * output_mul[:, None] * input_mul[None, :]


@_preserve_working_precision("values")
def fit_kronq_grid(values: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit an asymmetric affine grid per row with the 80-step shrink search."""

    bits = _validate_bits(bits)
    if not isinstance(values, torch.Tensor) or values.ndim != 2:
        raise KronQConfigError("KronQ grid fit values must be a two-dimensional tensor.")
    rows, columns = values.shape
    if rows <= 0 or columns <= 0:
        raise KronQConfigError("KronQ grid fit values must be non-empty.")
    _validate_finite_tensor(values, "grid fit values")
    dtype = values.dtype
    maxq = (1 << bits) - 1
    zero_scalar = torch.zeros((), dtype=dtype, device=values.device)
    row_bytes = max(1, columns * values.element_size())
    chunk_rows = max(1, min(rows, _GRID_CHUNK_BYTES // row_bytes))
    # Reuse one pair of scratch planes across every candidate and row chunk.
    codes = torch.empty(
        (chunk_rows, columns), dtype=dtype, device=values.device
    )
    residual = torch.empty(
        (chunk_rows, columns), dtype=dtype, device=values.device
    )
    out_scale = torch.zeros((rows,), dtype=dtype, device=values.device)
    out_zero = torch.zeros((rows,), dtype=dtype, device=values.device)
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        chunk = values[start:stop]
        chunk_rows_here = stop - start
        chunk_codes = codes[:chunk_rows_here]
        chunk_residual = residual[:chunk_rows_here]
        xmin = torch.minimum(chunk.min(dim=1).values, zero_scalar)
        xmax = torch.maximum(chunk.max(dim=1).values, zero_scalar)
        all_zero = (xmin == 0) & (xmax == 0)
        if bool(all_zero.any()):
            xmin = xmin.clone()
            xmax = xmax.clone()
            xmin[all_zero] = -1
            xmax[all_zero] = 1

        span = xmax - xmin
        if not _all_finite(span) or not bool((span > 0).all()):
            raise KronQConfigError(
                "KronQ grid fit span is non-finite or non-positive."
            )
        best = torch.full(
            (chunk_rows_here,), float("inf"), dtype=dtype, device=values.device
        )
        best_scale = torch.zeros_like(best)
        best_zero = torch.zeros_like(best)
        for index in range(_GRID_STEPS):
            p = 1.0 - index / _GRID_DENOM
            scale = p * span / maxq
            zero = torch.round(-p * xmin / scale)
            # Scores only select candidates. Keep the reusable out= buffers
            # off the autograd graph even when values is a live Parameter.
            # The selected scale and zero retain their original gradients.
            with torch.no_grad():
                torch.div(chunk, scale[:, None], out=chunk_codes)
                chunk_codes.round_()
                chunk_codes.add_(zero[:, None])
                chunk_codes.clamp_(0, maxq)
                torch.sub(chunk_codes, zero[:, None], out=chunk_residual)
                chunk_residual.mul_(scale[:, None])
                # The row span is constant across candidates. Normalize before the
                # power and reduction to keep the score in range.
                chunk_residual.sub_(chunk)
                chunk_residual.div_(span[:, None])
                chunk_residual.abs_()
                chunk_residual.pow_(_GRID_NORM)
                error = chunk_residual.sum(dim=1)
            # A subnormal scale can round down far enough to make zero exceed maxq.
            valid_grid = (scale > 0) & (zero >= 0) & (zero <= maxq)
            better = valid_grid & (error < best)
            # Keep the exact parameters that were scored, including the rounding
            # of the scalar shrink multiplication for FP16 and BF16 inputs.
            best = torch.where(better, error, best)
            best_scale = torch.where(better, scale, best_scale)
            best_zero = torch.where(better, zero, best_zero)
        if not _all_finite(best):
            raise KronQConfigError(
                "KronQ grid fit found no valid candidate for one or more rows."
            )
        out_scale[start:stop] = best_scale
        out_zero[start:stop] = best_zero
    return out_scale, out_zero


def _kronq_quantize_impl(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    drift: Optional[torch.Tensor],
    *,
    bits: int = 4,
    group_size: int = -1,
    damp_percent: float = 0.01,
    damp_auto_increment: float = 0.0,
    alpha: float = 0.25,
    block_size: int = 128,
    desc_act: bool = False,
    _owned_weight: bool = False,
    _owned_hessian: bool = False,
    _release_owner: Optional[BiIPResult] = None,
) -> KronQWorkingResult:
    """Quantize a weight already expressed in the working coordinate frame."""

    bits = _validate_bits(bits)
    group_size = _validate_group_size(group_size)
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise KronQConfigError(f"KronQ block_size must be a positive integer, got {block_size!r}.")
    if (
        isinstance(damp_percent, bool)
        or not isinstance(damp_percent, (int, float))
        or not math.isfinite(float(damp_percent))
        or float(damp_percent) < 0
    ):
        raise KronQConfigError("KronQ damp_percent must be finite and non-negative.")
    if (
        isinstance(damp_auto_increment, bool)
        or not isinstance(damp_auto_increment, (int, float))
        or not math.isfinite(float(damp_auto_increment))
        or float(damp_auto_increment) < 0
    ):
        raise KronQConfigError(
            "KronQ damp_auto_increment must be finite and non-negative."
        )
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or float(alpha) < 0
    ):
        raise KronQConfigError(f"KronQ alpha must be finite and non-negative, got {alpha!r}.")
    if not isinstance(desc_act, bool):
        raise KronQConfigError(f"KronQ desc_act must be a bool, got {desc_act!r}.")
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise KronQConfigError(
            "KronQ weight must be a two-dimensional tensor."
        )
    rows, columns = weight.shape
    if rows <= 0 or columns <= 0:
        raise KronQConfigError(
            "KronQ weight must be non-empty."
        )
    _validate_finite_tensor(weight, "weight")
    if not isinstance(hessian, torch.Tensor) or tuple(hessian.shape) != (columns, columns):
        raise KronQConfigError(
            f"KronQ hessian must have shape {(columns, columns)}."
        )
    _validate_finite_tensor(hessian, "hessian")
    if drift is None:
        drift = torch.zeros_like(hessian)
    elif not isinstance(drift, torch.Tensor) or tuple(drift.shape) != (columns, columns):
        raise KronQConfigError(
            f"KronQ drift must have shape {(columns, columns)}."
        )
    _validate_finite_tensor(drift, "drift")
    if hessian.device != weight.device or drift.device != weight.device:
        raise KronQConfigError(
            "KronQ hessian and drift must share the weight device."
        )

    dtype = (
        torch.float64
        if any(t.dtype == torch.float64 for t in (weight, hessian, drift))
        else torch.float32
    )
    w = (
        weight.to(dtype=dtype)
        if _owned_weight
        else weight.to(dtype=dtype, copy=True)
    )
    h = hessian.to(dtype=dtype)
    c = drift.to(dtype=dtype)
    maxq = (1 << bits) - 1

    if desc_act:
        perm = torch.argsort(torch.diagonal(h), descending=True, stable=True)
        w = w[:, perm]
        perm_chunk_rows = max(
            1,
            min(
                columns,
                _SOLVE_CHUNK_BYTES
                // max(1, 2 * columns * h.element_size()),
            ),
        )
        h = _permute_square_chunked(h, perm, perm_chunk_rows)
        c = _permute_square_chunked(c, perm, perm_chunk_rows)
        invperm = torch.argsort(perm, stable=True)
        hessian_owned = True
    else:
        invperm = None
        hessian_owned = _owned_hessian

    diag_mean = torch.diagonal(h).mean()
    if not bool(torch.isfinite(diag_mean)) or float(diag_mean) <= 0.0:
        raise KronQConfigError(
            "KronQ hessian diagonal must have positive finite mean."
        )

    orig_diag = torch.diagonal(h).clone()
    h_for_factor = h if hessian_owned else h.clone()
    factor, used_damp = recover_damped_hessian_factor(
        h_for_factor,
        damp_percent=float(damp_percent),
        damp_auto_increment=float(damp_auto_increment),
        name="kronq",
    )
    if factor is None or not _all_finite(factor):
        raise KronQConfigError(
            "KronQ hessian factorization failed (Cholesky decomposition)."
        )
    if damp_auto_increment == 0.0 and not torch.equal(
        h_for_factor.diagonal(), orig_diag
    ):
        raise KronQConfigError(
            "KronQ Hessian factorization failed with the configured damping "
            "and recovery disabled."
        )
    if not bool((torch.diagonal(factor) > 0).all()):
        raise KronQConfigError(
            "KronQ hessian factor has non-positive diagonal."
        )
    h = None
    h_for_factor = None
    orig_diag = None
    hessian = None
    if _release_owner is not None:
        _release_owner.hessian = None

    if float(alpha) > 0.0:
        p = c @ factor.T
        # The drift is no longer needed once its product with the factor is
        # materialized; release it before the second matrix product.
        c = None
        drift = None
        if _release_owner is not None:
            _release_owner.drift = None
        p.triu_(diagonal=1).mul_(float(alpha))
        p = p @ factor
        if not _all_finite(p):
            raise KronQConfigError(
                "KronQ drift correction matrix is non-finite."
            )
    else:
        p = None
        c = None
        drift = None
        if _release_owner is not None:
            _release_owner.drift = None

    grouped = group_size > 0
    group_width = columns if not grouped else int(group_size)
    groups = math.ceil(columns / group_width)

    group_scales = []
    group_zeros = []
    codes_perm = torch.zeros((rows, columns), dtype=torch.uint8, device=w.device)
    column_losses = torch.empty(columns, dtype=dtype, device=w.device)
    current_scale = None
    current_zero = None

    def fit_group(start: int) -> None:
        nonlocal current_scale, current_zero
        stop = min(start + group_width, columns)
        scale, zero = fit_kronq_grid(w[:, start:stop], bits)
        current_scale = scale
        current_zero = zero
        group_scales.append(scale)
        group_zeros.append(zero)

    for i1, i2 in _dynamic_group_processing_blocks(
        columns, block_size, group_width if grouped else -1
    ):
        # The preceding block has already propagated its feedback into w.
        if i1 % group_width == 0:
            fit_group(i1)
        count = i2 - i1
        w1 = w[:, i1:i2]
        err1 = torch.zeros(
            (rows, count), dtype=w.dtype, device=w.device
        )
        hinv1 = factor[i1:i2, i1:i2]
        p1 = p[i1:i2, i1:i2] if p is not None else None
        # The trailing drift update below must see each column's pre-update
        # working value, as the in-block drift term and GPTAQ's W1_pre do.
        w1_pre = (
            torch.empty((rows, count), dtype=w.dtype, device=w.device)
            if p is not None and i2 < columns
            else None
        )
        for i in range(count):
            col = i1 + i
            w_orig = w1[:, i]
            if w1_pre is not None:
                w1_pre[:, i].copy_(w_orig)
            scale = current_scale
            zero = current_zero
            c_col = torch.clamp(torch.round(w_orig / scale) + zero, 0, maxq)
            q_col = scale * (c_col - zero)
            codes_perm[:, col] = c_col.to(torch.uint8)
            d = hinv1[i, i]
            e = (w_orig - q_col) / d
            err1[:, i] = e
            column_losses[col] = ((w_orig - q_col) ** 2 / (d * d)).sum()
            delta = e.unsqueeze(1) * hinv1[i, i:].unsqueeze(0)
            if p1 is not None:
                delta -= w_orig.unsqueeze(1) * p1[i, i:].unsqueeze(0)
            w1[:, i:] -= delta
        if i2 < columns:
            update = err1 @ factor[i1:i2, i2:]
            if p is not None:
                product = w1_pre @ p[i1:i2, i2:]
                update.sub_(product)
                del product
            tail = columns - i2
            write_rows = max(
                1,
                min(
                    rows,
                    _CHECK_CHUNK_BYTES
                    // max(1, tail * w.element_size()),
                ),
            )
            for r0 in range(0, rows, write_rows):
                r1 = min(rows, r0 + write_rows)
                w[r0:r1, i2:] -= update[r0:r1]
            del update

    # The sum of finite FP32 column losses can exceed the FP32 range.
    # Reduce in FP64, staging only the column totals on devices without FP64.
    if column_losses.device.type not in ("cpu", "cuda"):
        column_losses = column_losses.cpu()
    loss_sum = float(column_losses.sum(dtype=torch.float64).item()) * 0.5
    scale_all = torch.stack(group_scales, dim=1)
    zero_all = torch.stack(group_zeros, dim=1)
    if desc_act:
        codes = codes_perm[:, invperm]
        if grouped:
            gid = (invperm // group_width).to(torch.int32)
        else:
            gid = None
    else:
        codes = codes_perm
        if grouped:
            gid = (
                torch.arange(columns, device=w.device, dtype=torch.int64)
                // group_width
            ).to(torch.int32)
        else:
            gid = None
    return KronQWorkingResult(
        codes=codes,
        scale=scale_all,
        zero=zero_all,
        gid=gid,
        loss_sum=float(loss_sum),
        stats={"damp": float(used_damp), "groups": int(groups)},
    )


@_preserve_working_precision("weight")
def kronq_quantize_working(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    drift: Optional[torch.Tensor],
    *,
    bits: int = 4,
    group_size: int = -1,
    damp_percent: float = 0.01,
    damp_auto_increment: float = 0.0,
    alpha: float = 0.25,
    block_size: int = 128,
    desc_act: bool = False,
) -> KronQWorkingResult:
    """Quantize a weight already expressed in the working coordinate frame."""

    return _kronq_quantize_impl(
        weight,
        hessian,
        drift,
        bits=bits,
        group_size=group_size,
        damp_percent=damp_percent,
        damp_auto_increment=damp_auto_increment,
        alpha=alpha,
        block_size=block_size,
        desc_act=desc_act,
    )


def _to_fp16_checked(
    tensor: torch.Tensor, name: str, *, nonzero: bool = False
) -> torch.Tensor:
    if not _all_finite(tensor):
        raise KronQConfigError(f"KronQ {name} contains non-finite values.")
    stored = tensor.to(torch.float16)
    if not _all_finite(stored):
        raise KronQConfigError(
            f"KronQ {name} overflows FP16 storage; refusing to persist a bad value."
        )
    if name == "scale":
        if not bool((stored > 0).all()):
            raise KronQConfigError(
                "KronQ FP16 scale underflowed to zero; refusing to persist the grid."
            )
    if nonzero and bool((stored == 0).any()):
        raise KronQConfigError(
            f"KronQ {name} underflowed to zero in FP16; refusing to persist it."
        )
    return stored


@torch.no_grad()
@_preserve_working_precision("weight")
def solve_kronq_weight(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    drift: Optional[torch.Tensor] = None,
    gradient_cov: Optional[torch.Tensor] = None,
    *,
    bits: int = 4,
    group_size: int = -1,
    damp_percent: float = 0.01,
    damp_auto_increment: float = 0.0,
    alpha: float = 0.25,
    block_size: int = 128,
    desc_act: bool = False,
    rotation: str = "hadamard",
    seed: int = 0,
    module_name: str = "",
    replay_dtype: Optional[torch.dtype] = None,
) -> KronQQuantResult:
    """Solve one projection and return the persisted ``kronq-v1`` payload.

    Fisher gradients are collected before this post-training solve. Keep the
    transformed Hessian and the persisted payload independent of the source
    parameter graph so factorization can reuse its Cholesky buffer.

    ``replay_dtype`` identifies the model weight dtype when the solver receives a
    widened working copy.
    """

    if replay_dtype is not None and not (
        isinstance(replay_dtype, torch.dtype) and replay_dtype.is_floating_point
    ):
        raise KronQConfigError("KronQ replay_dtype must be a floating-point dtype.")

    rotation = _validate_rotation(rotation)
    bits = _validate_bits(bits)
    group_size = _validate_group_size(group_size)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise KronQConfigError("KronQ weight must be a two-dimensional tensor.")
    rows, columns = weight.shape
    if rows <= 0 or columns <= 0:
        raise KronQConfigError("KronQ weight must be non-empty.")
    _validate_finite_tensor(weight, "weight")
    per_byte = 8 // bits
    if columns % per_byte:
        raise KronQConfigError(
            f"KronQ {bits}-bit packing requires in_features divisible by {per_byte}, "
            f"got {columns}."
        )
    if not isinstance(hessian, torch.Tensor) or tuple(hessian.shape) != (columns, columns):
        raise KronQConfigError(
            f"KronQ hessian must have shape {(columns, columns)}."
        )
    _validate_finite_tensor(hessian, "hessian")
    if drift is not None:
        if not isinstance(drift, torch.Tensor) or tuple(drift.shape) != (columns, columns):
            raise KronQConfigError(
                f"KronQ drift must have shape {(columns, columns)}."
            )
        _validate_finite_tensor(drift, "drift")
    if rotation == "hadamard":
        if gradient_cov is None:
            raise KronQConfigError(
                "KronQ rotation='hadamard' requires a gradient covariance matrix."
            )
        if not isinstance(gradient_cov, torch.Tensor) or gradient_cov.shape not in ((rows,), (rows, rows)):
            raise KronQConfigError(
                f"KronQ gradient covariance must have shape {(rows,)} or {(rows, rows)}."
            )
        _validate_finite_tensor(gradient_cov, "gradient covariance")
    elif gradient_cov is not None and isinstance(gradient_cov, torch.Tensor):
        _validate_finite_tensor(gradient_cov, "gradient covariance")

    device = weight.device
    work_dtype = (
        torch.float64
        if any(
            t is not None and t.dtype == torch.float64
            for t in (weight, hessian, drift, gradient_cov)
        )
        else torch.float32
    )
    sign_in, sign_out = kronq_signs(
        seed, module_name, columns, rows, dtype=work_dtype, device=device
    )
    biip = biip_preprocess(
        weight,
        hessian if hessian.device == device else hessian.to(device=device),
        None
        if drift is None
        else (drift if drift.device == device else drift.to(device=device)),
        None
        if gradient_cov is None
        else (
            gradient_cov
            if gradient_cov.device == device
            else gradient_cov.to(device=device)
        ),
        rotation=rotation,
        sign_in=sign_in,
        sign_out=sign_out,
        _owned_hessian=hessian.device != device,
        _owned_drift=drift is not None and drift.device != device,
    )
    weight_owned = (
        biip.weight.untyped_storage().data_ptr()
        != weight.untyped_storage().data_ptr()
    )
    hessian_owned = (
        biip.hessian.untyped_storage().data_ptr()
        != hessian.untyped_storage().data_ptr()
    )
    working = _kronq_quantize_impl(
        biip.weight,
        biip.hessian,
        biip.drift,
        bits=bits,
        group_size=group_size,
        damp_percent=damp_percent,
        damp_auto_increment=damp_auto_increment,
        alpha=alpha,
        block_size=block_size,
        desc_act=desc_act,
        _owned_weight=weight_owned,
        _owned_hessian=hessian_owned,
        _release_owner=biip,
    )
    biip.weight = None

    scale_work = working.scale
    zero_work = working.zero
    scale16 = _to_fp16_checked(scale_work, "scale")
    zero16 = _to_fp16_checked(zero_work, "zero")
    maxq = (1 << bits) - 1
    if bool(((zero16 < 0) | (zero16 > maxq)).any()) or not bool(
        torch.equal(zero16, torch.round(zero16))
    ):
        raise KronQConfigError("KronQ FP16 zero points are out of range or non-integer.")
    input_mul16 = _to_fp16_checked(biip.input_mul, "input_mul", nonzero=True)
    output_mul16 = _to_fp16_checked(biip.output_mul, "output_mul", nonzero=True)
    del biip

    scale_stored = scale16.to(dtype=work_dtype)
    zero_stored = zero16.to(dtype=work_dtype)
    input_mul_f = input_mul16.to(dtype=work_dtype)
    output_mul_f = output_mul16.to(dtype=work_dtype)
    if replay_dtype is None:
        replay_dtype = (
            weight.dtype
            if weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float32
        )
    packed = torch.empty(
        (rows, columns // per_byte),
        dtype=torch.uint8,
        device=working.codes.device,
    )
    effective = torch.empty(
        (rows, columns),
        dtype=replay_dtype,
        device=working.codes.device,
    )
    verify_rows = max(
        1,
        min(
            rows,
            _VERIFY_CHUNK_BYTES
            // max(1, columns * scale_work.element_size()),
        ),
    )
    mismatch_count = 0
    mismatch_max = 0
    recon_error = 0.0
    rotated = (
        torch.empty(
            (rows, columns),
            dtype=work_dtype,
            device=working.codes.device,
        )
        if rotation == "hadamard"
        else None
    )
    for start in range(0, rows, verify_rows):
        stop = min(rows, start + verify_rows)
        codes_chunk = working.codes[start:stop]
        work_decoded = decode_affine(
            codes_chunk,
            scale_work[start:stop],
            zero_work[start:stop],
            bits,
            gid=working.gid,
            group_size=group_size,
            dtype=work_dtype,
        )
        scale_chunk = scale_stored[start:stop]
        zero_chunk = zero_stored[start:stop]
        recovered = recover_codes(
            work_decoded,
            scale_chunk,
            zero_chunk,
            bits,
            gid=working.gid,
            group_size=group_size,
        )
        # A code difference is in [-15, 15] for the supported grids.
        mismatch = recovered.to(torch.int8).sub_(codes_chunk.to(torch.int8))
        mismatch_count += int(mismatch.count_nonzero().item())
        mismatch_max = max(mismatch_max, int(mismatch.abs_().amax().item()))
        del mismatch

        decoded_stored = decode_affine(
            recovered,
            scale_chunk,
            zero_chunk,
            bits,
            gid=working.gid,
            group_size=group_size,
            dtype=work_dtype,
        )
        chunk_error = float(
            work_decoded.sub_(decoded_stored).abs_().amax().item()
        )
        if not math.isfinite(chunk_error):
            raise KronQConfigError("KronQ stored-grid reconstruction is not finite.")
        if chunk_error > recon_error:
            recon_error = chunk_error
        del work_decoded

        packed[start:stop].copy_(pack_codes(recovered, bits))
        if rotated is not None:
            # Right-multiply by the input Hadamard factor per row chunk.  The
            # row-dimension factor is applied after the loop in column chunks.
            rotated[start:stop].copy_(matmul_hadU(decoded_stored))
        else:
            _write_effective(
                decoded_stored,
                output_mul_f[start:stop],
                input_mul_f,
                effective[start:stop],
                replay_dtype,
            )
    if rotated is not None:
        _left_hadamard_columns(rotated)
        _write_effective(
            rotated, output_mul_f, input_mul_f, effective, replay_dtype
        )

    validate_kronq_tensors(
        packed,
        scale16,
        zero16,
        input_mul=input_mul16,
        output_mul=output_mul16,
        in_features=columns,
        out_features=rows,
        bits=bits,
        group_size=group_size,
        rotation=rotation,
        gid=working.gid,
    )
    stats = {
        "layout_version": KRONQ_LAYOUT_VERSION,
        "bits": bits,
        "group_size": group_size,
        "rotation": rotation,
        "seed": int(seed),
        "alpha": float(alpha),
        "block_size": int(block_size),
        "desc_act": bool(desc_act),
        "damp": float(working.stats.get("damp", 0.0)),
        "loss_sum": float(working.loss_sum),
        "mismatch_count": mismatch_count,
        "mismatch_max": mismatch_max,
        "recon_max_error": recon_error,
    }
    return KronQQuantResult(
        codes=packed,
        scale=scale16,
        zero=zero16,
        gid=working.gid,
        input_mul=input_mul16,
        output_mul=output_mul16,
        rotation=rotation,
        quantized_weight=effective,
        in_features=columns,
        out_features=rows,
        bits=bits,
        group_size=group_size,
        desc_act=bool(desc_act),
        stats=stats,
    )


class KronQ(GPTAQ):
    """KronQ quantizer task for one ``nn.Linear``/``Conv1D`` layer."""

    def __init__(
        self,
        module: nn.Module,
        qcfg: Optional[KronQConfig] = None,
        region_timer=None,
        *,
        gradient_cov: Optional[torch.Tensor] = None,
    ):
        if qcfg is None:
            qcfg = KronQConfig()
        self.G = gradient_cov
        self.quant_result: Optional[KronQQuantResult] = None
        alpha_active = float(qcfg.alpha) > 0.0
        NativeHessianGPTQ.__init__(
            self, module, qcfg, region_timer, use_native_delta=alpha_active
        )
        self.quantizer.configure(perchannel=True)

    @torch.inference_mode()
    def quantize(self):
        start = time.time()
        self._finalize_gptaq_hessian()
        if self.nsamples == 0 or self.H is None:
            raise KronQConfigError(
                f"KronQ: module `{self.name}` received no calibration samples; "
                "refusing to quantize without observations."
            )
        if self._tp_pad_cols:
            raise KronQConfigError(
                f"KronQ: module `{self.name}` has tensor-parallel padding, which is unsupported."
            )
        if self.G is None and self.qcfg.rotation == "hadamard":
            raise KronQConfigError(
                f"KronQ: module `{self.name}` has no gradient covariance for hadamard rotation."
            )
        module_name = getattr(self._named_module, "full_name", None) or self.name
        source_dtype = self.module.weight.dtype
        # The solver leaves borrowed inputs untouched, so the source weight
        # can be handed over after the same shape normalization as
        # ``clone_module`` without an unconditional FP32 copy.  The previous
        # clone duplicated a whole weight plane while BiIP normalized its
        # borrowed working copy.  Unsupported dtypes or FP64 metadata keep the
        # established clone path.
        metadata = (self.H, self.dXXT if self._use_native_delta else None, self.G)
        direct_weight = (
            not self._tp_pad_cols
            and self.module.weight.dtype
            in (torch.float16, torch.bfloat16, torch.float32)
            and all(
                tensor is None or tensor.dtype != torch.float64
                for tensor in metadata
            )
        )
        if direct_weight:
            weight = self.module.weight.data
            if weight.device != self.H.device:
                weight = safe_move_to(weight, self.H.device)
            if isinstance(self.module, nn.Embedding):
                weight = weight.t()
            elif isinstance(self.module, _ConvNd):
                weight = weight.flatten(1)
            elif is_transformers_conv1d(self.module):
                weight = weight.t()
            if not weight.is_contiguous():
                weight = weight.contiguous()
        else:
            weight = self.clone_module(device=self.H.device)
        hessian = self.H
        drift = self.dXXT if self._use_native_delta else None
        result = solve_kronq_weight(
            weight,
            hessian,
            drift,
            self.G,
            bits=int(self.qcfg.bits),
            group_size=int(self.qcfg.group_size),
            damp_percent=float(self.qcfg.damp_percent),
            damp_auto_increment=float(self.qcfg.damp_auto_increment),
            alpha=float(self.qcfg.alpha),
            block_size=int(self.qcfg.block_size),
            desc_act=bool(self.qcfg.desc_act),
            rotation=str(self.qcfg.rotation),
            seed=int(self.qcfg.seed),
            module_name=str(module_name),
            replay_dtype=source_dtype,
        )
        duration = time.time() - start
        avg_loss = self._token_normalized_avg_loss(
            float(result.stats.get("loss_sum", 0.0)),
            int(self._gptaq_batch_request_count),
            int(self.nsamples),
        )
        if not math.isfinite(avg_loss):
            raise KronQConfigError(f"KronQ: module `{self.name}` produced a non-finite loss.")
        result.stats["duration"] = duration
        result.stats["loss"] = float(avg_loss)
        result.stats["nsamples"] = int(self.nsamples)
        self.quant_result = result
        return result, duration, avg_loss

    def free(self):
        self.G = None
        self.quant_result = None
        super().free()


__all__ = [
    "KronQConfigError",
    "BiIPResult",
    "KronQWorkingResult",
    "KronQQuantResult",
    "KronQ",
    "kronq_signs",
    "biip_preprocess",
    "kronq_effective_weight",
    "fit_kronq_grid",
    "kronq_quantize_working",
    "solve_kronq_weight",
]
