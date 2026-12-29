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

from ..utils.logger import setup_logger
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
    if not bool(torch.isfinite(tensor).all()):
        raise KronQConfigError(f"KronQ {name} contains non-finite values.")


def _seed_for_side(seed: int, module_name: str, side: str) -> int:
    payload = f"{int(seed)}|{module_name}|{side}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little")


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


def _rht_square(matrix: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Return ``T^T diag(signs) matrix diag(signs) T`` for a square matrix."""

    scaled = matrix * signs[:, None] * signs[None, :]
    # Right-multiply by T, then use the transpose to left-multiply by T^T.
    left = matmul_hadUt(scaled.T).T
    return matmul_hadUt(left)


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
    if drift is None:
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
    if bool(dead.any()):
        h = h.clone()
        w = w.clone()
        c = c.clone()
        h[dead, dead] = 1
        w[:, dead] = 0
        c[:, dead] = 0
    if rotation == "none":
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
    if not bool(torch.isfinite(sign_in).all()) or not bool(torch.isfinite(sign_out).all()):
        raise KronQConfigError(
            "KronQ sign vectors must be finite."
        )
    if not (
        bool((sign_in.abs() == 1).all()) and bool((sign_out.abs() == 1).all())
    ):
        raise KronQConfigError(
            "KronQ sign vectors must contain only +/-1."
        )

    h_max = h.abs().max().clamp(min=_NORM_DENOM_FLOOR)
    h = h / h_max
    c = c / h_max
    grad_diag = g if g.ndim == 1 else g.diagonal()
    dead_g = grad_diag == 0
    grad_diag = grad_diag.masked_fill(dead_g, 1)
    # A Gram is positive semidefinite, so its maximum absolute entry is
    # on the diagonal. The production solve consumes only these variances.
    g_max = grad_diag.max().clamp(min=_NORM_DENOM_FLOOR)

    diag_h = torch.diagonal(h).clamp(min=_SCALE_FLOOR)
    col_sq = (w * w).sum(dim=0).clamp(min=_SCALE_FLOOR)
    scale_h = (diag_h / col_sq).sqrt().sqrt().clamp(min=_SCALE_FLOOR)
    w = w * scale_h[None, :]
    h = h / scale_h[None, :] / scale_h[:, None]
    c = c / scale_h[None, :] / scale_h[:, None]

    diag_g = (grad_diag / g_max).clamp(min=_SCALE_FLOOR)
    row_sq = (w * w).sum(dim=1).clamp(min=_SCALE_FLOOR)
    scale_g = (diag_g / row_sq).sqrt().sqrt().clamp(min=_SCALE_FLOOR)
    w = w * scale_g[:, None]

    if not (
        bool(torch.isfinite(w).all())
        and bool(torch.isfinite(h).all())
        and bool(torch.isfinite(c).all())
        and bool(torch.isfinite(scale_g).all())
    ):
        raise KronQConfigError(
            "BiIP produced non-finite working statistics."
        )

    signed = (w * sign_out[:, None]) * sign_in[None, :]
    b = matmul_hadUt(matmul_hadUt(signed.T).T)
    h_rot = _rht_square(h, sign_in)
    h_rot = (h_rot + h_rot.T) / 2
    c_rot = _rht_square(c, sign_in)
    g_rot = None
    if return_gradient_cov:
        g_scaled = (g / g_max) / scale_g[None, :] / scale_g[:, None]
        g_rot = _rht_square(g_scaled, sign_out)
        g_rot = (g_rot + g_rot.T) / 2

    input_mul = sign_in / scale_h
    output_mul = sign_out / scale_g
    return BiIPResult(
        weight=b,
        hessian=h_rot,
        drift=c_rot,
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
    xmin = torch.minimum(values.min(dim=1).values, zero_scalar)
    xmax = torch.maximum(values.max(dim=1).values, zero_scalar)
    all_zero = (xmin == 0) & (xmax == 0)
    if bool(all_zero.any()):
        xmin = xmin.clone()
        xmax = xmax.clone()
        xmin[all_zero] = -1
        xmax[all_zero] = 1

    span = xmax - xmin
    if not bool(torch.isfinite(span).all()) or not bool((span > 0).all()):
        raise KronQConfigError("KronQ grid fit span is non-finite or non-positive.")
    best = torch.full((rows,), float("inf"), dtype=dtype, device=values.device)
    best_scale = torch.zeros_like(best)
    best_zero = torch.zeros_like(best)
    for index in range(_GRID_STEPS):
        p = 1.0 - index / _GRID_DENOM
        scale = p * span / maxq
        zero = torch.round(-p * xmin / scale)
        codes = torch.clamp(
            torch.round(values / scale[:, None]) + zero[:, None], 0, maxq
        )
        decoded = scale[:, None] * (codes - zero[:, None])
        # The row span is constant across candidates. Normalize before the
        # power and reduction to keep the score in range.
        residual = (decoded - values) / span[:, None]
        error = residual.abs().pow(_GRID_NORM).sum(dim=1)
        # A subnormal scale can round down far enough to make zero exceed maxq.
        valid_grid = (scale > 0) & (zero >= 0) & (zero <= maxq)
        better = valid_grid & (error < best)
        # Keep the exact parameters that were scored, including the rounding
        # of the scalar shrink multiplication for FP16 and BF16 inputs.
        best = torch.where(better, error, best)
        best_scale = torch.where(better, scale, best_scale)
        best_zero = torch.where(better, zero, best_zero)
    if not bool(torch.isfinite(best).all()):
        raise KronQConfigError(
            "KronQ grid fit found no valid candidate for one or more rows."
        )
    return best_scale, best_zero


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
    w = weight.to(dtype=dtype).clone()
    h = hessian.to(dtype=dtype)
    c = drift.to(dtype=dtype)
    maxq = (1 << bits) - 1

    if desc_act:
        perm = torch.argsort(torch.diagonal(h), descending=True, stable=True)
        w = w[:, perm]
        h = h[perm][:, perm]
        c = c[perm][:, perm]
        invperm = torch.argsort(perm, stable=True)
    else:
        invperm = None

    diag_mean = torch.diagonal(h).mean()
    if not bool(torch.isfinite(diag_mean)) or float(diag_mean) <= 0.0:
        raise KronQConfigError(
            "KronQ hessian diagonal must have positive finite mean."
        )

    h_for_factor = h.clone()
    factor, used_damp = recover_damped_hessian_factor(
        h_for_factor,
        damp_percent=float(damp_percent),
        damp_auto_increment=float(damp_auto_increment),
        name="kronq",
    )
    if factor is None or not bool(torch.isfinite(factor).all()):
        raise KronQConfigError(
            "KronQ hessian factorization failed (Cholesky decomposition)."
        )
    if damp_auto_increment == 0.0 and not torch.equal(
        h_for_factor.diagonal(), h.diagonal()
    ):
        raise KronQConfigError(
            "KronQ Hessian factorization failed with the configured damping "
            "and recovery disabled."
        )
    if not bool((torch.diagonal(factor) > 0).all()):
        raise KronQConfigError(
            "KronQ hessian factor has non-positive diagonal."
        )

    if float(alpha) > 0.0:
        p = (c @ factor.T).triu_(diagonal=1).mul_(float(alpha)) @ factor
        if not bool(torch.isfinite(p).all()):
            raise KronQConfigError(
                "KronQ drift correction matrix is non-finite."
            )
    else:
        p = None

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
        w1 = w[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        hinv1 = factor[i1:i2, i1:i2]
        p1 = p[i1:i2, i1:i2] if p is not None else None
        # The trailing drift update below must see each column's pre-update
        # working value, as the in-block drift term and GPTAQ's W1_pre do.
        w1_pre = (
            torch.empty_like(w1) if p is not None and i2 < columns else None
        )
        for i in range(count):
            col = i1 + i
            w_orig = w1[:, i].clone()
            if w1_pre is not None:
                w1_pre[:, i] = w_orig
            scale = current_scale
            zero = current_zero
            c_col = torch.clamp(torch.round(w_orig / scale) + zero, 0, maxq)
            q_col = scale * (c_col - zero)
            codes_perm[:, col] = c_col.to(torch.uint8)
            d = hinv1[i, i]
            e = (w_orig - q_col) / d
            err1[:, i] = e
            column_losses[col] = ((w_orig - q_col) ** 2 / (d * d)).sum()
            if p1 is None:
                w1[:, i:] -= e.unsqueeze(1) * hinv1[i, i:].unsqueeze(0)
            else:
                w1[:, i:] -= (
                    e.unsqueeze(1) * hinv1[i, i:].unsqueeze(0)
                    - w_orig.unsqueeze(1) * p1[i, i:].unsqueeze(0)
                )
        if i2 < columns:
            update = err1 @ factor[i1:i2, i2:]
            if p is not None:
                update = update - w1_pre @ p[i1:i2, i2:]
            w[:, i2:] -= update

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


def _to_fp16_checked(
    tensor: torch.Tensor, name: str, *, nonzero: bool = False
) -> torch.Tensor:
    if not bool(torch.isfinite(tensor).all()):
        raise KronQConfigError(f"KronQ {name} contains non-finite values.")
    stored = tensor.to(torch.float16)
    if not bool(torch.isfinite(stored).all()):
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
    w = weight.to(device=device, dtype=work_dtype)
    h = hessian.to(device=device, dtype=work_dtype)
    c = None if drift is None else drift.to(device=device, dtype=work_dtype)
    g = None if gradient_cov is None else gradient_cov.to(device=device, dtype=work_dtype)

    sign_in, sign_out = kronq_signs(
        seed, module_name, columns, rows, dtype=work_dtype, device=device
    )
    biip = biip_preprocess(
        w, h, c, g, rotation=rotation, sign_in=sign_in, sign_out=sign_out
    )
    working = kronq_quantize_working(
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
    )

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

    work_decoded = decode_affine(
        working.codes,
        scale_work,
        zero_work,
        bits,
        gid=working.gid,
        group_size=group_size,
        dtype=work_dtype,
    )
    scale_stored = scale16.to(dtype=work_dtype)
    zero_stored = zero16.to(dtype=work_dtype)
    recovered = recover_codes(
        work_decoded,
        scale_stored,
        zero_stored,
        bits,
        gid=working.gid,
        group_size=group_size,
    )
    # A code difference is in [-15, 15] for the supported grids.
    mismatch = recovered.to(torch.int8).sub_(working.codes.to(torch.int8))
    mismatch_count = int(mismatch.count_nonzero().item())
    mismatch_max = int(mismatch.abs_().amax().item())
    del mismatch

    decoded_stored = decode_affine(
        recovered,
        scale_stored,
        zero_stored,
        bits,
        gid=working.gid,
        group_size=group_size,
        dtype=work_dtype,
    )
    recon_error = float(work_decoded.sub_(decoded_stored).abs_().amax().item())
    del work_decoded
    if not math.isfinite(recon_error):
        raise KronQConfigError("KronQ stored-grid reconstruction is not finite.")

    packed = pack_codes(recovered, bits)
    input_mul_f = input_mul16.to(dtype=work_dtype)
    output_mul_f = output_mul16.to(dtype=work_dtype)
    effective = kronq_effective_weight(
        decoded_stored, input_mul_f, output_mul_f, rotation=rotation
    )
    if not bool(torch.isfinite(effective).all()):
        raise KronQConfigError("KronQ effective weight contains non-finite values.")
    if replay_dtype is None:
        replay_dtype = (
            weight.dtype
            if weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.float32
        )
    effective = effective.to(dtype=replay_dtype)
    if not bool(torch.isfinite(effective).all()):
        raise KronQConfigError(f"KronQ replay weight overflows `{replay_dtype}`.")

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
