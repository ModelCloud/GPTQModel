# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room FlatQuant solver and block trainer.

The implementation follows arXiv:2410.09426v4 (FlatQuant): each decoder block
learns invertible Kronecker-factored input transforms ``P = D (L ⊗ R)`` together
with per-row weight clipping and per-token activation clipping against its dense
teacher output.  The transformed weight is folded and encoded on symmetric
per-group grids.  No author code is used.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._pytree import tree_map_only
from torch.utils.checkpoint import checkpoint as _checkpoint

from ..nn_modules.qlinear._numerics import fp32_epilogue_context
from .flatquant_codec import (
    LAYOUT_ID,
    encode_weight,
    validate_act_bits,
    validate_bits,
    validate_group_size,
)


_MIN_SCALE = 1e-5
_MAX_CONDITION = 1e8
_ACTIVATION_TILE_ELEMENTS = 4 << 20
_WEIGHT_TILE_ELEMENTS = 2 << 20


class FlatQuantError(ValueError):
    """Invalid FlatQuant configuration, data or numerical state."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_positive_int(value: Any, name: str) -> int:
    if not _is_int(value) or value <= 0:
        raise FlatQuantError(f"FlatQuant {name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_finite_float(value: Any, name: str, *, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FlatQuantError(f"FlatQuant {name} must be a finite number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise FlatQuantError(f"FlatQuant {name} must be finite, got {value!r}.")
    if minimum is not None and number < minimum:
        raise FlatQuantError(f"FlatQuant {name} must be >= {minimum}, got {value!r}.")
    return number


def _validate_tensor(tensor: Any, name: str) -> torch.Tensor:
    if not torch.is_tensor(tensor):
        raise FlatQuantError(f"FlatQuant {name} must be a torch.Tensor.")
    if not tensor.is_floating_point():
        raise FlatQuantError(f"FlatQuant {name} must be a floating tensor, got {tensor.dtype}.")
    if not bool(torch.isfinite(tensor).all()):
        raise FlatQuantError(f"FlatQuant {name} contains non-finite values.")
    return tensor


def _training_tensor(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    moved = tensor.detach().to(device=device, dtype=dtype)
    if moved.is_inference():
        moved = moved.clone()
    return moved


def _device_tensor(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    moved = tensor.detach() if tensor.device == device else tensor.detach().to(device=device)
    if moved.is_inference():
        moved = moved.clone()
    return moved


# ---------------------------------------------------------------------------
# Linear algebra helpers


def _stored_factor_inverse(stored: torch.Tensor, name: str, key: str) -> torch.Tensor:
    """Check invertibility after rounding to the checkpoint representation."""
    inverse, info = torch.linalg.inv_ex(stored.double())
    if bool(info != 0) or not bool(torch.isfinite(inverse).all()):
        raise FlatQuantError(f"FlatQuant {name} factor for `{key}` is singular in FP16.")
    return inverse


def factor_dims(n: int) -> Tuple[int, int]:
    """Return the balanced factor pair ``(r, s)`` with ``r * s == n`` and ``r <= s``."""

    n = _validate_positive_int(n, "factor dimension")
    limit = math.isqrt(n)
    best = None
    for left in range(limit, 0, -1):
        if n % left != 0:
            continue
        right = n // left
        candidate = (left, right)
        if best is None or left + right < best[0] + best[1]:
            best = candidate
        break
    if best is None:
        raise FlatQuantError(f"Cannot factor dimension {n}.")
    return best


def kron_right(
    x: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    scale: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Compute ``x @ kron(left, right)`` for row-vector layouts.

    For ``x`` with last dimension ``r * s``, this is
    ``(left.T @ x.reshape(..., r, s) @ right).reshape(...)``.
    """

    if not torch.is_tensor(x) or x.ndim < 1:
        raise FlatQuantError("FlatQuant kron_right input must be a tensor with at least one dimension.")
    if not torch.is_tensor(left) or left.ndim != 2 or left.shape[0] != left.shape[1]:
        raise FlatQuantError("FlatQuant kron_right left factor must be a square matrix.")
    if not torch.is_tensor(right) or right.ndim != 2 or right.shape[0] != right.shape[1]:
        raise FlatQuantError("FlatQuant kron_right right factor must be a square matrix.")
    rows, cols = int(left.shape[0]), int(right.shape[0])
    if rows <= 0 or cols <= 0:
        raise FlatQuantError("FlatQuant kron_right factors must have positive dimensions.")
    if int(x.shape[-1]) != rows * cols:
        raise FlatQuantError(
            f"FlatQuant kron_right input width {x.shape[-1]} does not match factor sizes "
            f"{rows} x {cols} = {rows * cols}."
        )
    for tensor, name in ((x, "input"), (left, "left"), (right, "right")):
        if not torch.is_floating_point(tensor):
            raise FlatQuantError(f"FlatQuant kron_right {name} must be floating point.")
        if not bool(torch.isfinite(tensor).all()):
            raise FlatQuantError(f"FlatQuant kron_right {name} contains non-finite values.")
    output_dtype = x.dtype if out_dtype is None else out_dtype
    if scale is not None:
        if not torch.is_tensor(scale) or not scale.is_floating_point():
            raise FlatQuantError("FlatQuant kron_right scale must be a floating tensor.")
        if scale.ndim != 1 or int(scale.shape[0]) != int(x.shape[-1]):
            raise FlatQuantError(
                f"FlatQuant kron_right scale must have {int(x.shape[-1])} entries, got {tuple(scale.shape)}."
            )
        if not bool(torch.isfinite(scale).all()):
            raise FlatQuantError("FlatQuant kron_right scale contains non-finite values.")
    work = x.to(dtype=torch.float32)
    if scale is not None:
        if work is x or work.data_ptr() == x.data_ptr():
            work = work.clone()
        work.mul_(scale.to(device=work.device, dtype=torch.float32))
    left_work = left.to(device=work.device, dtype=torch.float32)
    right_work = right.to(device=work.device, dtype=torch.float32)
    lead = work.shape[:-1]
    matrices = work.reshape(-1, rows, cols)
    projected = torch.matmul(left_work.transpose(-1, -2), matrices)
    del work, matrices, x
    projected = torch.matmul(projected, right_work)
    return projected.reshape(*lead, rows * cols).to(dtype=output_dtype)


def cayley_orthogonal(skew: torch.Tensor) -> torch.Tensor:
    """Map a skew-symmetric matrix to an orthogonal matrix via Cayley."""

    if not torch.is_tensor(skew) or skew.ndim != 2:
        raise FlatQuantError("FlatQuant Cayley input must be a two-dimensional tensor.")
    if skew.shape[0] != skew.shape[1] or skew.shape[0] <= 0:
        raise FlatQuantError("FlatQuant Cayley input must be a non-empty square matrix.")
    _validate_tensor(skew, "Cayley input")
    if not bool(torch.allclose(skew, -skew.transpose(-1, -2), rtol=1e-5, atol=1e-5)):
        raise FlatQuantError("FlatQuant Cayley input must be skew-symmetric.")
    work = skew.to(dtype=torch.float64)
    eye = torch.eye(work.shape[0], dtype=torch.float64, device=work.device)
    result = torch.linalg.solve(eye + work, eye - work)
    return result.to(dtype=skew.dtype)


class KroneckerTransform(nn.Module):
    """Invertible Kronecker-factored transform ``P = D (L ⊗ R)``.

    Each factor is ``U diag(sigma) V^T`` with orthogonal ``U`` and ``V``
    parameterized through the Cayley map.  The per-channel diagonal ``D`` is a
    positive parameter.
    """

    def __init__(
        self,
        left_size: int,
        right_size: int,
        *,
        init: str = "identity",
        diag_init: Optional[torch.Tensor] = None,
        seed: int = 0,
        device=None,
    ):
        super().__init__()
        left_size = _validate_positive_int(left_size, "left_size")
        right_size = _validate_positive_int(right_size, "right_size")
        if init not in ("identity", "random"):
            raise FlatQuantError(f"FlatQuant transform init must be 'identity' or 'random', got {init!r}.")
        if not _is_int(seed):
            raise FlatQuantError(f"FlatQuant transform seed must be an integer, got {seed!r}.")
        self.left_size = left_size
        self.right_size = right_size
        self.in_features = left_size * right_size
        self.init = init
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        if diag_init is None:
            diag = torch.ones(self.in_features, dtype=torch.float32)
        else:
            diag = torch.as_tensor(diag_init, dtype=torch.float32).detach().clone()
            if diag.ndim != 1 or diag.numel() != self.in_features:
                raise FlatQuantError(
                    f"FlatQuant diag_init must have shape ({self.in_features},), got {tuple(diag.shape)}."
                )
            if not bool(torch.isfinite(diag).all()) or not bool((diag > 0).all()):
                raise FlatQuantError("FlatQuant diag_init must be finite and positive.")

        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))

        def _make_pair(size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if init == "identity":
                raw_u = torch.zeros(size, size, dtype=torch.float32)
                raw_v = torch.zeros(size, size, dtype=torch.float32)
                log_sigma = torch.zeros(size, dtype=torch.float32)
            else:
                raw_u = torch.randn(size, size, generator=generator, dtype=torch.float32) * 0.1
                raw_v = torch.randn(size, size, generator=generator, dtype=torch.float32) * 0.1
                log_sigma = torch.randn(size, generator=generator, dtype=torch.float32) * 0.05
            return raw_u, raw_v, log_sigma

        raw_ul, raw_vl, log_sl = _make_pair(left_size)
        raw_ur, raw_vr, log_sr = _make_pair(right_size)
        self.raw_u_left = nn.Parameter(raw_ul.to(self.device))
        self.raw_v_left = nn.Parameter(raw_vl.to(self.device))
        self.log_sigma_left = nn.Parameter(log_sl.to(self.device))
        self.raw_u_right = nn.Parameter(raw_ur.to(self.device))
        self.raw_v_right = nn.Parameter(raw_vr.to(self.device))
        self.log_sigma_right = nn.Parameter(log_sr.to(self.device))
        self.log_diag = nn.Parameter(torch.log(diag).to(self.device))

    def _orthogonal_pair(self, raw_u: torch.Tensor, raw_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skew_u = raw_u - raw_u.transpose(-1, -2)
        skew_v = raw_v - raw_v.transpose(-1, -2)
        return cayley_orthogonal(skew_u), cayley_orthogonal(skew_v)

    def _factor(self, raw_u: torch.Tensor, raw_v: torch.Tensor, log_sigma: torch.Tensor):
        u, v = self._orthogonal_pair(raw_u, raw_v)
        sigma = torch.exp(log_sigma)
        factor = u @ torch.diag(sigma) @ v.transpose(-1, -2)
        inverse = v @ torch.diag(1.0 / sigma) @ u.transpose(-1, -2)
        return factor, inverse, sigma

    def left_matrix(self) -> torch.Tensor:
        return self._factor(self.raw_u_left, self.raw_v_left, self.log_sigma_left)[0]

    def right_matrix(self) -> torch.Tensor:
        return self._factor(self.raw_u_right, self.raw_v_right, self.log_sigma_right)[0]

    def inverse_left_matrix(self) -> torch.Tensor:
        return self._factor(self.raw_u_left, self.raw_v_left, self.log_sigma_left)[1]

    def inverse_right_matrix(self) -> torch.Tensor:
        return self._factor(self.raw_u_right, self.raw_v_right, self.log_sigma_right)[1]

    def diag_scale(self) -> torch.Tensor:
        return torch.exp(self.log_diag)

    def inverse_diag_scale(self) -> torch.Tensor:
        return torch.exp(-self.log_diag)

    def diagnostics(self) -> Dict[str, Any]:
        with torch.no_grad():
            left, inv_left, sigma_left = self._factor(self.raw_u_left, self.raw_v_left, self.log_sigma_left)
            right, inv_right, sigma_right = self._factor(self.raw_u_right, self.raw_v_right, self.log_sigma_right)
            diag = self.diag_scale()
            finite = bool(
                torch.isfinite(left).all()
                and torch.isfinite(right).all()
                and torch.isfinite(diag).all()
                and torch.isfinite(inv_left).all()
                and torch.isfinite(inv_right).all()
            )
            min_sigma = float(torch.minimum(sigma_left.min(), sigma_right.min()).item())
            max_sigma = float(torch.maximum(sigma_left.max(), sigma_right.max()).item())
            diag_min = float(diag.min().item())
            diag_max = float(diag.max().item())
            if not finite or min_sigma <= 0 or diag_min <= 0:
                condition = float("inf")
            else:
                condition = (max_sigma / min_sigma) * (diag_max / diag_min)
        return {
            "finite": finite,
            "min_sigma": min_sigma,
            "condition": condition,
        }

    def _check_state(self) -> None:
        info = self.diagnostics()
        if not info["finite"]:
            raise FlatQuantError("FlatQuant Kronecker transform contains non-finite values.")
        if info["min_sigma"] <= 0:
            raise FlatQuantError("FlatQuant Kronecker transform singular value reached zero.")
        if not math.isfinite(info["condition"]) or info["condition"] >= _MAX_CONDITION:
            raise FlatQuantError(f"FlatQuant Kronecker transform condition number is too large: {info['condition']}.")

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        self._check_state()
        diag = self.diag_scale()
        if x.shape[-1] != self.in_features:
            raise FlatQuantError(f"FlatQuant transform expected width {self.in_features}, got {x.shape[-1]}.")
        return kron_right(x * diag, self.left_matrix(), self.right_matrix())

    def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
        self._check_state()
        diag = self.inverse_diag_scale()
        if x.shape[-1] != self.in_features:
            raise FlatQuantError(f"FlatQuant inverse_transform expected width {self.in_features}, got {x.shape[-1]}.")
        return kron_right(x, self.inverse_left_matrix(), self.inverse_right_matrix()) * diag

    def fold_weight(self, weight: torch.Tensor) -> torch.Tensor:
        self._check_state()
        if weight.shape[-1] != self.in_features:
            raise FlatQuantError(f"FlatQuant fold_weight expected width {self.in_features}, got {weight.shape[-1]}.")
        return kron_right(
            weight / self.diag_scale(),
            self.inverse_left_matrix().transpose(-1, -2),
            self.inverse_right_matrix().transpose(-1, -2),
        )


# ---------------------------------------------------------------------------
# Fake quantization


def _round_ste(value: torch.Tensor) -> torch.Tensor:
    return (torch.round(value) - value).detach() + value


def _quant_work_dtype(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.dtype in (torch.float32, torch.float64) else tensor.to(torch.float32)


def _prepare_row_logit(
    logit: Optional[torch.Tensor],
    rows: int,
    *,
    name: str,
    reference: torch.Tensor,
) -> Optional[torch.Tensor]:
    if logit is None:
        return None
    if not torch.is_tensor(logit):
        raise FlatQuantError(f"FlatQuant {name} must be a tensor or None.")
    if not torch.isfinite(logit).all():
        raise FlatQuantError(f"FlatQuant {name} contains non-finite values.")
    if logit.device != reference.device or logit.dtype != reference.dtype:
        logit = logit.to(device=reference.device, dtype=reference.dtype)
    if logit.numel() == 1:
        return logit.reshape(1, 1).expand(rows, 1)
    if tuple(logit.shape) == (rows, 1):
        return logit
    if tuple(logit.shape) == (rows,):
        return logit.reshape(rows, 1)
    raise FlatQuantError(f"FlatQuant {name} shape {tuple(logit.shape)} cannot broadcast to {(rows, 1)}.")


def _validate_quant_weight(weight: Any) -> torch.Tensor:
    if not torch.is_tensor(weight):
        raise FlatQuantError("FlatQuant weight must be a torch.Tensor.")
    if weight.ndim != 2 or weight.shape[0] <= 0 or weight.shape[1] <= 0:
        raise FlatQuantError(f"FlatQuant weight must be a non-empty 2D tensor, got shape {tuple(weight.shape)}.")
    _validate_tensor(weight, "weight")
    return weight


def _clip_weight_rows(
    weight: torch.Tensor,
    low_logit: Optional[torch.Tensor],
    up_logit: Optional[torch.Tensor],
) -> torch.Tensor:
    # Anchor the extrema at zero so one-sided rows are only clipped toward zero.
    row_max = weight.amax(dim=1, keepdim=True).clamp_min(0) if up_logit is not None else None
    if low_logit is not None:
        row_min = weight.amin(dim=1, keepdim=True).clamp_max(0)
        weight = torch.maximum(weight, row_min * torch.sigmoid(low_logit))
    if row_max is not None:
        weight = torch.minimum(weight, row_max * torch.sigmoid(up_logit))
    return weight


def _quantize_activation_rows(
    rows: torch.Tensor,
    a_bits: int,
    low_factor: Optional[torch.Tensor],
    up_factor: Optional[torch.Tensor],
    *,
    ste: bool = False,
) -> torch.Tensor:
    amin = rows.amin(dim=-1, keepdim=True).clamp_max(0)
    amax = rows.amax(dim=-1, keepdim=True).clamp_min(0)
    if low_factor is not None:
        amin = amin * low_factor
    if up_factor is not None:
        amax = amax * up_factor
    qmax = float((1 << (a_bits - 1)) - 1)
    scale = torch.maximum(-amin, amax) / qmax
    # A collapsed grid decodes to zero, including one-sided rows clipped to zero.
    divisor = scale.masked_fill(scale == 0, 1)
    normalized = (rows / divisor).clamp(-(qmax + 1), qmax)
    codes = _round_ste(normalized) if ste else torch.round(normalized)
    return codes * scale


def _quantize_activation_rows_inplace(
    rows: torch.Tensor,
    a_bits: int,
    low_factor: Optional[torch.Tensor],
    up_factor: Optional[torch.Tensor],
    *,
    tile_elements: int = 1 << 20,
) -> torch.Tensor:
    """Quantize owned FP32 activation rows in bounded row chunks in place."""

    if rows.ndim != 2:
        raise FlatQuantError("FlatQuant activation rows must be two-dimensional.")
    columns = int(rows.shape[-1])
    if columns <= 0:
        raise FlatQuantError("FlatQuant activation rows must have a positive last dimension.")
    rows_per_chunk = max(1, int(tile_elements) // max(1, columns))
    for start in range(0, int(rows.shape[0]), rows_per_chunk):
        stop = min(start + rows_per_chunk, int(rows.shape[0]))
        chunk = rows[start:stop]
        chunk.copy_(_quantize_activation_rows(chunk, a_bits, low_factor, up_factor))
    return rows


def fake_quant_weight(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size,
    low_logit: Optional[torch.Tensor] = None,
    up_logit: Optional[torch.Tensor] = None,
    tile_elements: int = _WEIGHT_TILE_ELEMENTS,
) -> torch.Tensor:
    """Symmetric per-row group fake quantization with optional row clipping."""

    try:
        bits = validate_bits(bits)
        group_size = validate_group_size(group_size)
    except ValueError as exc:
        raise FlatQuantError(str(exc)) from exc
    weight = _validate_quant_weight(weight)
    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    low = _prepare_row_logit(low_logit, rows, name="low_logit", reference=weight)
    up = _prepare_row_logit(up_logit, rows, name="up_logit", reference=weight)
    tile = int(tile_elements)
    if tile <= 0:
        raise FlatQuantError(f"FlatQuant weight tile size must be positive, got {tile_elements!r}.")
    rows_per_chunk = max(1, tile // max(1, columns))
    chunks = []
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        part_weight = weight[start:stop]
        low_chunk = low[start:stop] if low is not None else None
        up_chunk = up[start:stop] if up is not None else None
        if torch.is_grad_enabled() and part_weight.requires_grad:
            if low_chunk is None and up_chunk is None:
                chunk = _checkpoint(
                    lambda w: _fake_quant_weight_chunk(_quant_work_dtype(w), None, None, bits, group_size),
                    part_weight,
                    use_reentrant=False,
                )
            elif low_chunk is None:
                chunk = _checkpoint(
                    lambda w, u: _fake_quant_weight_chunk(_quant_work_dtype(w), None, u, bits, group_size),
                    part_weight,
                    up_chunk,
                    use_reentrant=False,
                )
            elif up_chunk is None:
                chunk = _checkpoint(
                    lambda w, l: _fake_quant_weight_chunk(_quant_work_dtype(w), l, None, bits, group_size),
                    part_weight,
                    low_chunk,
                    use_reentrant=False,
                )
            else:
                chunk = _checkpoint(
                    lambda w, l, u: _fake_quant_weight_chunk(
                        _quant_work_dtype(w), l, u, bits, group_size
                    ),
                    part_weight,
                    low_chunk,
                    up_chunk,
                    use_reentrant=False,
                )
        else:
            chunk = _fake_quant_weight_chunk(
                _quant_work_dtype(part_weight), low_chunk, up_chunk, bits, group_size
            )
        chunks.append(chunk.to(dtype=weight.dtype))
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)


def _fake_quant_weight_chunk(
    work: torch.Tensor,
    low: Optional[torch.Tensor],
    up: Optional[torch.Tensor],
    bits: int,
    group_size,
) -> torch.Tensor:
    work = _clip_weight_rows(work, low, up)
    return _fake_quant_weight_rows(work, bits=bits, group_size=group_size)


def _fake_quant_weight_rows(
    work: torch.Tensor,
    *,
    bits: int,
    group_size,
) -> torch.Tensor:
    rows = int(work.shape[0])
    columns = int(work.shape[1])
    qmax = float((1 << (bits - 1)) - 1)
    lower = -(qmax + 1.0)
    if group_size <= 0 or group_size >= columns:
        peak = work.abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(peak, min=_MIN_SCALE) / qmax
        codes = _round_ste(work / scale).clamp(lower, qmax)
        return codes * scale
    full = columns // group_size
    tail = columns - full * group_size
    if full > 0 and work.is_contiguous():
        view = work.as_strided((rows, full, group_size), (columns, group_size, 1))
        peak = view.abs().amax(dim=2, keepdim=True)
        scale = torch.clamp(peak, min=_MIN_SCALE) / qmax
        codes = _round_ste(view / scale).clamp(lower, qmax)
        result = (codes * scale).reshape(rows, full * group_size)
        if tail > 0:
            part = work[:, full * group_size :]
            peak = part.abs().amax(dim=1, keepdim=True)
            scale = torch.clamp(peak, min=_MIN_SCALE) / qmax
            codes = _round_ste(part / scale).clamp(lower, qmax)
            result = torch.cat([result, codes * scale], dim=1)
        return result
    parts = []
    start = 0
    while start < columns:
        stop = min(start + group_size, columns)
        part = work[:, start:stop]
        peak = part.abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(peak, min=_MIN_SCALE) / qmax
        codes = _round_ste(part / scale).clamp(lower, qmax)
        parts.append(codes * scale)
        start = stop
    return torch.cat(parts, dim=1)


def fake_quant_activation(
    x: torch.Tensor,
    *,
    a_bits: int,
    low_logit: Optional[torch.Tensor] = None,
    up_logit: Optional[torch.Tensor] = None,
    tile_elements: int = _ACTIVATION_TILE_ELEMENTS,
) -> torch.Tensor:
    """Symmetric per-token activation fake quantization with optional clipping."""

    try:
        a_bits = validate_act_bits(a_bits)
    except ValueError as exc:
        raise FlatQuantError(str(exc)) from exc
    if not torch.is_tensor(x) or x.ndim < 1:
        raise FlatQuantError("FlatQuant activation must be a tensor with at least one dimension.")
    _validate_tensor(x, "activation")
    if a_bits == 16:
        return x
    lead = x.shape[:-1]
    columns = int(x.shape[-1])
    if columns <= 0:
        raise FlatQuantError("FlatQuant activation must have a positive last dimension.")
    rows = int(math.prod(lead)) if len(lead) else 1
    work_dtype = torch.float32 if x.dtype not in (torch.float32, torch.float64) else x.dtype
    reference = torch.empty(0, dtype=work_dtype, device=x.device)
    low = _prepare_row_logit(low_logit, rows, name="low_logit", reference=reference)
    up = _prepare_row_logit(up_logit, rows, name="up_logit", reference=reference)
    flat = x.reshape(rows, columns)
    if rows == 0:
        return x.clone()
    tile = int(tile_elements)
    if tile <= 0:
        raise FlatQuantError(f"FlatQuant activation tile size must be positive, got {tile_elements!r}.")
    low_factor = torch.sigmoid(low) if low is not None else None
    up_factor = torch.sigmoid(up) if up is not None else None
    rows_per_chunk = max(1, tile // max(1, columns))
    chunks = []
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        work = flat[start:stop]
        low_chunk = low_factor[start:stop] if low_factor is not None else None
        up_chunk = up_factor[start:stop] if up_factor is not None else None
        if torch.is_grad_enabled() and (
            work.requires_grad
            or (low_chunk is not None and low_chunk.requires_grad)
            or (up_chunk is not None and up_chunk.requires_grad)
        ):
            if low_chunk is None and up_chunk is None:
                quantized = _checkpoint(
                    lambda w: _quantize_activation_rows(_quant_work_dtype(w), a_bits, None, None, ste=True),
                    work,
                    use_reentrant=False,
                )
            elif up_chunk is None:
                quantized = _checkpoint(
                    lambda w, l: _quantize_activation_rows(_quant_work_dtype(w), a_bits, l, None, ste=True),
                    work,
                    low_chunk,
                    use_reentrant=False,
                )
            elif low_chunk is None:
                quantized = _checkpoint(
                    lambda w, u: _quantize_activation_rows(_quant_work_dtype(w), a_bits, None, u, ste=True),
                    work,
                    up_chunk,
                    use_reentrant=False,
                )
            else:
                quantized = _checkpoint(
                    lambda w, l, u: _quantize_activation_rows(
                        _quant_work_dtype(w), a_bits, l, u, ste=True
                    ),
                    work,
                    low_chunk,
                    up_chunk,
                    use_reentrant=False,
                )
        else:
            quantized = _quantize_activation_rows(
                _quant_work_dtype(work),
                a_bits,
                low_chunk,
                up_chunk,
                ste=True,
            )
        chunks.append(quantized.to(dtype=x.dtype))
    result = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    return result.reshape(x.shape)


# ---------------------------------------------------------------------------
# Dataclasses


@dataclass
class FlatQuantTargetSpec:
    """One linear projection optimized by the block trainer."""

    name: str
    bits: int
    a_bits: int
    group_size: int
    transform_group: Optional[str] = None


@dataclass
class FlatQuantTargetResult:
    """Learned transform, packed grid and clipping metadata for one target."""

    name: str
    left: torch.Tensor
    right: torch.Tensor
    diag: torch.Tensor
    transformed_weight: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    act_clip: torch.Tensor
    stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FlatQuantQuantResult:
    """Packed payload and metadata for one FlatQuant projection."""

    codes: torch.Tensor
    scales: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    diag: torch.Tensor
    act_clip: torch.Tensor
    bias: Optional[torch.Tensor]
    in_features: int
    out_features: int
    bits: int
    a_bits: int
    group_size: int
    stats: Dict[str, Any] = field(default_factory=dict)
    layout_version: str = LAYOUT_ID


def _module_device(module: nn.Module) -> torch.device:
    for parameter in module.parameters():
        return parameter.device
    for buffer in module.buffers():
        return buffer.device
    return torch.device("cpu")


def _replace_submodule(root: nn.Module, name: str, replacement: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    if hasattr(parent, "_modules") and parts[-1] in parent._modules:
        parent._modules[parts[-1]] = replacement
    else:
        setattr(parent, parts[-1], replacement)


def _extract_tensor(value: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(value):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _extract_tensor(item)
            if found is not None:
                return found
        return None
    if isinstance(value, dict):
        for item in value.values():
            found = _extract_tensor(item)
            if found is not None:
                return found
        return None
    return None


class _FlatQuantLinear(nn.Module):
    """Trainable linear projection wrapper for one FlatQuant target."""

    def __init__(
        self,
        source: nn.Linear,
        *,
        spec: FlatQuantTargetSpec,
        transform: KroneckerTransform,
        clip_init_logit: float,
        lwc: bool,
        lac: bool,
        device: torch.device,
    ):
        super().__init__()
        self.spec = spec
        self.transform = transform
        self.lwc = lwc
        self.lac = lac and spec.a_bits < 16
        self.register_buffer(
            "weight",
            source.weight.detach().to(device=device, dtype=torch.float32),
        )
        if source.bias is not None:
            self.register_buffer(
                "bias",
                source.bias.detach().to(device=device, dtype=torch.float32),
            )
        else:
            self.register_buffer("bias", None)
        out_features = int(source.weight.shape[0])
        if lwc:
            self.w_low = nn.Parameter(
                torch.full((out_features, 1), clip_init_logit, dtype=torch.float32, device=device)
            )
            self.w_up = nn.Parameter(
                torch.full((out_features, 1), clip_init_logit, dtype=torch.float32, device=device)
            )
        if self.lac:
            self.a_low = nn.Parameter(torch.full((1,), clip_init_logit, dtype=torch.float32, device=device))
            self.a_up = nn.Parameter(torch.full((1,), clip_init_logit, dtype=torch.float32, device=device))

    def clip_parameters(self) -> List[nn.Parameter]:
        parameters: List[nn.Parameter] = []
        if self.lwc:
            parameters.extend([self.w_low, self.w_up])
        if self.lac:
            parameters.extend([self.a_low, self.a_up])
        return parameters

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        transformed = self.transform.transform(hidden_states)
        if self.lac:
            transformed = fake_quant_activation(
                transformed,
                a_bits=self.spec.a_bits,
                low_logit=self.a_low,
                up_logit=self.a_up,
            )
        weight = self.transform.fold_weight(self.weight)
        if self.lwc:
            weight = fake_quant_weight(
                weight,
                bits=self.spec.bits,
                group_size=self.spec.group_size,
                low_logit=self.w_low,
                up_logit=self.w_up,
            )
        else:
            weight = fake_quant_weight(
                weight,
                bits=self.spec.bits,
                group_size=self.spec.group_size,
            )
        return F.linear(transformed, weight, self.bias)


class FlatQuantBlockTrainer:
    """Learn per-block Kronecker transforms and clipping against dense outputs."""

    def __init__(
        self,
        pristine_block: nn.Module,
        targets: Sequence[FlatQuantTargetSpec],
        *,
        device=None,
        seed: int = 0,
        transform_init: str = "identity",
        clip_init_logit: float = 4.0,
        diag_init: str = "ones",
        diag_alpha: float = 0.3,
        activation_peaks: Optional[Mapping[str, torch.Tensor]] = None,
        weight_peaks: Optional[Mapping[str, torch.Tensor]] = None,
        lwc: bool = True,
        lac: bool = True,
    ):
        with torch.inference_mode(False), torch.enable_grad():
            self._setup(
                pristine_block,
                targets,
                device=device,
                seed=seed,
                transform_init=transform_init,
                clip_init_logit=clip_init_logit,
                diag_init=diag_init,
                diag_alpha=diag_alpha,
                activation_peaks=activation_peaks,
                weight_peaks=weight_peaks,
                lwc=lwc,
                lac=lac,
            )

    def _setup(
        self,
        pristine_block,
        targets,
        *,
        device,
        seed,
        transform_init,
        clip_init_logit,
        diag_init,
        diag_alpha,
        activation_peaks,
        weight_peaks,
        lwc,
        lac,
    ) -> None:
        if not isinstance(pristine_block, nn.Module):
            raise FlatQuantError("FlatQuant pristine_block must be a torch module.")
        if isinstance(targets, FlatQuantTargetSpec):
            raise FlatQuantError("FlatQuant targets must be a non-empty sequence.")
        if not isinstance(targets, Sequence) or len(targets) == 0:
            raise FlatQuantError("FlatQuant targets must be a non-empty sequence.")
        if not isinstance(transform_init, str) or transform_init not in ("identity", "random"):
            raise FlatQuantError(f"FlatQuant transform_init must be 'identity' or 'random', got {transform_init!r}.")
        if not isinstance(diag_init, str) or diag_init not in ("ones", "smoothquant"):
            raise FlatQuantError(f"FlatQuant diag_init must be 'ones' or 'smoothquant', got {diag_init!r}.")
        if not isinstance(lwc, bool) or not isinstance(lac, bool):
            raise FlatQuantError("FlatQuant lwc and lac must be booleans.")
        if not _is_int(seed):
            raise FlatQuantError(f"FlatQuant seed must be an integer, got {seed!r}.")
        clip_init_logit = _validate_finite_float(clip_init_logit, "clip_init_logit")
        diag_alpha = _validate_finite_float(diag_alpha, "diag_alpha")
        if diag_alpha < 0.0 or diag_alpha > 1.0:
            raise FlatQuantError(f"FlatQuant diag_alpha must lie in [0, 1], got {diag_alpha!r}.")

        self.pristine_block = pristine_block
        self._device = torch.device(device) if device is not None else _module_device(pristine_block)
        self.specs = list(targets)
        names = [spec.name for spec in self.specs]
        if len(set(names)) != len(names):
            raise FlatQuantError("FlatQuant target names must be unique.")

        normalized: List[FlatQuantTargetSpec] = []
        sources: Dict[str, nn.Linear] = {}
        for spec in self.specs:
            if not isinstance(spec, FlatQuantTargetSpec):
                raise FlatQuantError("FlatQuant targets must be FlatQuantTargetSpec entries.")
            if not isinstance(spec.name, str) or not spec.name:
                raise FlatQuantError("FlatQuant target names must be non-empty strings.")
            try:
                bits = validate_bits(spec.bits)
                a_bits = validate_act_bits(spec.a_bits)
                group_size = validate_group_size(spec.group_size)
            except (ValueError, TypeError) as exc:
                raise FlatQuantError(str(exc)) from exc
            if spec.transform_group is not None and not isinstance(spec.transform_group, str):
                raise FlatQuantError("FlatQuant transform_group must be a string or None.")
            try:
                source = pristine_block.get_submodule(spec.name)
            except (AttributeError, KeyError) as exc:
                raise FlatQuantError(f"FlatQuant target `{spec.name}` does not exist.") from exc
            if not isinstance(source, nn.Linear):
                raise FlatQuantError(f"FlatQuant target `{spec.name}` must be nn.Linear, got {type(source).__name__}.")
            if source.in_features <= 0 or source.out_features <= 0:
                raise FlatQuantError(f"FlatQuant target `{spec.name}` must have positive dimensions.")
            normalized.append(
                FlatQuantTargetSpec(
                    name=spec.name,
                    bits=bits,
                    a_bits=a_bits,
                    group_size=group_size,
                    transform_group=spec.transform_group,
                )
            )
            sources[spec.name] = source
        self.specs = normalized

        groups: Dict[str, List[FlatQuantTargetSpec]] = {}
        for spec in self.specs:
            key = spec.transform_group if spec.transform_group is not None else f"single::{spec.name}"
            groups.setdefault(key, []).append(spec)
        group_order = list(groups)
        for key in group_order:
            members = groups[key]
            widths = {sources[member.name].in_features for member in members}
            if len(widths) != 1:
                raise FlatQuantError(f"FlatQuant transform group `{key}` mixes input widths {sorted(widths)}.")
        if diag_init == "smoothquant" and (activation_peaks is None or weight_peaks is None):
            raise FlatQuantError("FlatQuant smoothquant initialization requires activation and weight peaks.")

        working = copy.deepcopy(pristine_block)
        working = working.to(device=self._device, dtype=torch.float32)
        working.train(pristine_block.training)

        transforms: Dict[str, KroneckerTransform] = {}
        wrappers: Dict[str, _FlatQuantLinear] = {}
        for group_index, key in enumerate(group_order):
            members = groups[key]
            in_features = sources[members[0].name].in_features
            left_size, right_size = factor_dims(in_features)
            diag = torch.ones(in_features, dtype=torch.float32)
            # A routed expert without calibration tokens has no activation peak.
            observed = [member for member in members if diag_init == "smoothquant" and member.name in activation_peaks]
            if observed:
                act = None
                wgt = None
                for member in observed:
                    act_peak = torch.as_tensor(activation_peaks[member.name], dtype=torch.float32).detach()
                    wgt_peak = torch.as_tensor(weight_peaks[member.name], dtype=torch.float32).detach()
                    if act_peak.ndim != 1 or act_peak.numel() != in_features:
                        raise FlatQuantError(
                            f"FlatQuant activation peaks for `{member.name}` must have {in_features} entries."
                        )
                    if wgt_peak.ndim != 1 or wgt_peak.numel() != in_features:
                        raise FlatQuantError(
                            f"FlatQuant weight peaks for `{member.name}` must have {in_features} entries."
                        )
                    if not bool(torch.isfinite(act_peak).all()) or not bool(torch.isfinite(wgt_peak).all()):
                        raise FlatQuantError(f"FlatQuant peaks for `{member.name}` must be finite.")
                    act = act_peak if act is None else torch.maximum(act, act_peak)
                    wgt = wgt_peak if wgt is None else torch.maximum(wgt, wgt_peak)
                act = torch.clamp(act, min=_MIN_SCALE)
                wgt = torch.clamp(wgt, min=_MIN_SCALE)
                diag = (wgt.pow(1.0 - diag_alpha) / act.pow(diag_alpha)).clamp(min=_MIN_SCALE)
                if not bool(torch.isfinite(diag).all()) or not bool((diag > 0).all()):
                    raise FlatQuantError(f"FlatQuant smoothquant initialization for group `{key}` is invalid.")
            transform = KroneckerTransform(
                left_size,
                right_size,
                init=transform_init,
                diag_init=diag,
                seed=int(seed) + group_index,
                device=self._device,
            )
            transforms[key] = transform
            for member in members:
                source = working.get_submodule(member.name)
                wrapper = _FlatQuantLinear(
                    source,
                    spec=member,
                    transform=transform,
                    clip_init_logit=clip_init_logit,
                    lwc=lwc,
                    lac=lac,
                    device=self._device,
                )
                _replace_submodule(working, member.name, wrapper)
                wrappers[member.name] = wrapper

        transform_params: List[nn.Parameter] = []
        seen = set()
        for transform in transforms.values():
            for parameter in transform.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    transform_params.append(parameter)
        clip_params: List[nn.Parameter] = []
        seen_clip = set()
        for wrapper in wrappers.values():
            for parameter in wrapper.clip_parameters():
                if id(parameter) not in seen_clip:
                    seen_clip.add(id(parameter))
                    clip_params.append(parameter)
        trainable_ids = {id(p) for p in transform_params} | {id(p) for p in clip_params}
        for parameter in working.parameters():
            parameter.requires_grad_(id(parameter) in trainable_ids)

        self.working_block = working
        self._groups = groups
        self._transforms = transforms
        self._wrappers = wrappers
        self._transform_params = transform_params
        self._clip_params = clip_params
        self._lwc = lwc
        self._lac = lac

    # ------------------------------------------------------------------ data

    def _prepare_inputs(self, inputs: Any) -> List[List[torch.Tensor]]:
        if not isinstance(inputs, (list, tuple)) or len(inputs) == 0:
            raise FlatQuantError("FlatQuant inputs must be a non-empty sequence of batches.")
        batches: List[List[torch.Tensor]] = []
        for batch in inputs:
            if not isinstance(batch, (list, tuple)) or len(batch) == 0:
                raise FlatQuantError("FlatQuant inputs must contain non-empty lists/tuples of positional tensors.")
            tensors = []
            for tensor in batch:
                if not torch.is_tensor(tensor):
                    raise FlatQuantError("FlatQuant input batch entries must be tensors.")
                moved = _training_tensor(tensor, self._device, torch.float32)
                if not bool(torch.isfinite(moved).all()):
                    raise FlatQuantError("FlatQuant inputs contain non-finite values.")
                tensors.append(moved)
            batches.append(tensors)
        return batches

    def _prepare_targets(self, targets: Any, expected: int) -> List[torch.Tensor]:
        if not isinstance(targets, (list, tuple)) or len(targets) != expected:
            raise FlatQuantError("FlatQuant targets must be a sequence matching the number of input batches.")
        result: List[torch.Tensor] = []
        for target in targets:
            tensor = _extract_tensor(target)
            if tensor is None:
                raise FlatQuantError("FlatQuant target batch has no tensor.")
            moved = _training_tensor(tensor, self._device, torch.float32)
            if not bool(torch.isfinite(moved).all()):
                raise FlatQuantError("FlatQuant targets contain non-finite values.")
            result.append(moved)
        return result

    def _prepare_kwargs(self, batch_kwargs: Any, expected: int) -> List[Dict[str, Any]]:
        if batch_kwargs is None:
            return [{} for _ in range(expected)]
        if not isinstance(batch_kwargs, (list, tuple)) or len(batch_kwargs) != expected:
            raise FlatQuantError("FlatQuant batch_kwargs must match the number of input batches.")
        prepared: List[Dict[str, Any]] = []
        for kwargs in batch_kwargs:
            if kwargs is None:
                prepared.append({})
                continue
            if not isinstance(kwargs, Mapping):
                raise FlatQuantError("FlatQuant batch_kwargs entries must be mappings or None.")
            converted: Dict[str, Any] = {}
            for key, value in kwargs.items():
                if torch.is_tensor(value):
                    converted[key] = _device_tensor(value, self._device)
                elif isinstance(value, (list, tuple)):
                    converted[key] = [
                        _device_tensor(item, self._device) if torch.is_tensor(item) else item for item in value
                    ]
                else:
                    converted[key] = value
            prepared.append(converted)
        return prepared

    # ------------------------------------------------------------------ train

    def train(
        self,
        *,
        inputs: Any,
        targets: Any,
        batch_kwargs: Any = None,
        epochs: int = 15,
        lr: float = 5e-3,
        clip_lr: float = 5e-2,
        weight_decay: float = 0.0,
        micro_batch: int = 4,
        warmup_steps: int = 0,
    ) -> Dict[str, FlatQuantTargetResult]:
        if not _is_int(epochs) or epochs < 0:
            raise FlatQuantError(f"FlatQuant epochs must be a non-negative integer, got {epochs!r}.")
        if not _is_int(micro_batch) or micro_batch < 1:
            raise FlatQuantError(f"FlatQuant micro_batch must be a positive integer, got {micro_batch!r}.")
        if not _is_int(warmup_steps) or warmup_steps < 0:
            raise FlatQuantError(f"FlatQuant warmup_steps must be a non-negative integer, got {warmup_steps!r}.")
        lr = _validate_finite_float(lr, "lr")
        clip_lr = _validate_finite_float(clip_lr, "clip_lr")
        weight_decay = _validate_finite_float(weight_decay, "weight_decay", minimum=0.0)
        if lr <= 0 or clip_lr <= 0:
            raise FlatQuantError("FlatQuant learning rates must be positive.")

        input_batches = self._prepare_inputs(inputs)
        target_batches = self._prepare_targets(targets, len(input_batches))
        kwargs_list = self._prepare_kwargs(batch_kwargs, len(input_batches))
        started = time.perf_counter()

        with torch.inference_mode(False), torch.enable_grad(), fp32_epilogue_context(self._device.type):
            if epochs == 0:
                with torch.no_grad():
                    losses = [
                        self._forward_loss(input_batches[index], kwargs_list[index], target_batches[index])
                        for index in range(len(input_batches))
                    ]
                final_loss = float(torch.stack(losses).mean().item())
                if not math.isfinite(final_loss):
                    raise FlatQuantError("FlatQuant initial calibration loss is non-finite.")
            else:
                final_loss = self._optimize(
                    input_batches=input_batches,
                    target_batches=target_batches,
                    kwargs_list=kwargs_list,
                    epochs=epochs,
                    lr=lr,
                    clip_lr=clip_lr,
                    weight_decay=weight_decay,
                    micro_batch=micro_batch,
                    warmup_steps=warmup_steps,
                )
            results = self._collect_results(
                inputs=input_batches,
                final_loss=final_loss,
                epochs=epochs,
                duration=time.perf_counter() - started,
            )
        return results

    def _forward_loss(
        self,
        batch: List[torch.Tensor],
        kwargs: Dict[str, Any],
        target: torch.Tensor,
    ) -> torch.Tensor:
        # Prepared batches are shared with the caller and across epochs. Give
        # only the current replay writable inputs, including nested kwargs.
        values, options = tree_map_only(torch.Tensor, torch.clone, (batch, kwargs))
        output = self.working_block(*values, **options)
        if not torch.is_tensor(output):
            raise FlatQuantError("FlatQuant block forward must return a tensor during calibration.")
        if tuple(output.shape) != tuple(target.shape):
            raise FlatQuantError(
                f"FlatQuant output shape {tuple(output.shape)} does not match target shape {tuple(target.shape)}."
            )
        loss = F.mse_loss(output.float(), target.float(), reduction="mean")
        if not torch.isfinite(loss).all():
            raise FlatQuantError("FlatQuant calibration loss became non-finite.")
        return loss

    def _optimize(
        self,
        *,
        input_batches: List[List[torch.Tensor]],
        target_batches: List[torch.Tensor],
        kwargs_list: List[Dict[str, Any]],
        epochs: int,
        lr: float,
        clip_lr: float,
        weight_decay: float,
        micro_batch: int,
        warmup_steps: int,
    ) -> float:
        parameter_groups = []
        base_lrs = []
        if self._transform_params:
            parameter_groups.append({"params": self._transform_params, "lr": lr})
            base_lrs.append(lr)
        if self._clip_params:
            parameter_groups.append({"params": self._clip_params, "lr": clip_lr})
            base_lrs.append(clip_lr)
        if not parameter_groups:
            raise FlatQuantError("FlatQuant trainer has no trainable parameters.")
        optimizer = torch.optim.AdamW(parameter_groups, weight_decay=weight_decay)
        samples = len(input_batches)
        steps_per_epoch = (samples + micro_batch - 1) // micro_batch
        total_steps = epochs * steps_per_epoch
        warmup = min(int(warmup_steps), total_steps)
        step_index = 0
        last_epoch_loss = float("nan")
        for _ in range(epochs):
            epoch_loss_sum = 0.0
            epoch_steps = 0
            for start in range(0, samples, micro_batch):
                stop = min(start + micro_batch, samples)
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.0
                count = 0
                for index in range(start, stop):
                    loss = self._forward_loss(
                        input_batches[index],
                        kwargs_list[index],
                        target_batches[index],
                    )
                    loss_sum = loss_sum + loss
                    count += 1
                batch_loss = loss_sum / float(count)
                if not torch.isfinite(batch_loss).all():
                    raise FlatQuantError("FlatQuant training loss became non-finite.")
                batch_loss.backward()
                if warmup > 0 and step_index < warmup:
                    factor = float(step_index + 1) / float(warmup)
                else:
                    denominator = max(1, total_steps - warmup)
                    progress = (step_index - warmup) / float(denominator)
                    progress = min(1.0, max(0.0, progress))
                    factor = 1e-3 + (1.0 - 1e-3) * 0.5 * (1.0 + math.cos(math.pi * progress))
                for group, base in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base * factor
                optimizer.step()
                step_index += 1
                value = float(batch_loss.detach().item())
                if not math.isfinite(value):
                    raise FlatQuantError("FlatQuant training loss became non-finite.")
                epoch_loss_sum += value
                epoch_steps += 1
            last_epoch_loss = epoch_loss_sum / max(1, epoch_steps)
        if not math.isfinite(last_epoch_loss):
            raise FlatQuantError("FlatQuant training loss became non-finite.")
        return last_epoch_loss

    def _collect_results(
        self,
        *,
        inputs: List[List[torch.Tensor]],
        final_loss: float,
        epochs: int,
        duration: float,
    ) -> Dict[str, FlatQuantTargetResult]:
        results: Dict[str, FlatQuantTargetResult] = {}
        stored_transforms = {}
        with torch.no_grad():
            for key, transform in self._transforms.items():
                factors = []
                for name, matrix in (("left", transform.left_matrix()), ("right", transform.right_matrix())):
                    stored = matrix.to(torch.float16)
                    if not bool(torch.isfinite(stored).all()):
                        raise FlatQuantError(f"FlatQuant {name} factor for `{key}` is not representable in FP16.")
                    inverse = _stored_factor_inverse(stored, name, key)
                    factors.append((stored.float(), inverse.T.float()))
                diag = transform.diag_scale().to(torch.float16).float()
                if not bool((torch.isfinite(diag) & (diag > 0)).all()):
                    raise FlatQuantError(f"FlatQuant channel scaling for `{key}` must be finite and positive in FP16.")
                stored_transforms[key] = (*factors, diag)
        for spec in self.specs:
            source = self.pristine_block.get_submodule(spec.name)
            key = spec.transform_group if spec.transform_group is not None else f"single::{spec.name}"
            (left, inv_left_t), (right, inv_right_t), diag = stored_transforms[key]
            wrapper = self._wrappers[spec.name]
            with torch.no_grad():
                weight = source.weight.detach().to(device=self._device, dtype=torch.float32)
                folded = kron_right(weight / diag, inv_left_t, inv_right_t)
                del weight
                if not bool(torch.isfinite(folded).all()):
                    raise FlatQuantError(f"FlatQuant folded weight for `{spec.name}` is non-finite.")
                if self._lwc:
                    folded = _clip_weight_rows(folded, wrapper.w_low, wrapper.w_up)
                if not bool(torch.isfinite(folded).all()):
                    raise FlatQuantError(f"FlatQuant clipped weight for `{spec.name}` is non-finite.")
                grid = encode_weight(
                    folded,
                    bits=spec.bits,
                    group_size=spec.group_size,
                )
                if self._lac and spec.a_bits < 16:
                    act_clip = (
                        torch.stack(
                            [
                                torch.sigmoid(wrapper.a_low.detach()),
                                torch.sigmoid(wrapper.a_up.detach()),
                            ]
                        )
                        .reshape(2)
                        .to(torch.float32)
                    )
                else:
                    act_clip = torch.ones(2, dtype=torch.float32, device=self._device)
                stats = {
                    "loss": float(final_loss),
                    "nsamples": int(len(inputs)),
                    "epochs": int(epochs),
                    "duration": float(duration),
                }
                results[spec.name] = FlatQuantTargetResult(
                    name=spec.name,
                    left=left,
                    right=right,
                    diag=diag,
                    transformed_weight=folded.detach(),
                    codes=grid.codes,
                    scales=grid.scales,
                    act_clip=act_clip,
                    stats=stats,
                )
        return results


__all__ = [
    "FlatQuantError",
    "KroneckerTransform",
    "FlatQuantTargetSpec",
    "FlatQuantTargetResult",
    "FlatQuantQuantResult",
    "FlatQuantBlockTrainer",
    "factor_dims",
    "kron_right",
    "cayley_orthogonal",
    "fake_quant_weight",
    "fake_quant_activation",
]
