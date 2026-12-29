# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MagR: activation-aware weight-magnitude preprocessing.

Clean-room implementation of the proximal weight preprocessing described in
``MagR: Weight Magnitude Reduction for Enhancing Post-Training Quantization``
(arXiv:2406.00800v2).  MagR minimizes

    F(U) = 1/2 tr((U - W0) H (U - W0)^T) + alpha * sum_i sum_G ||U[i, G]||_inf

with H = X^T X over a calibration set, then leaves the quantizer (RTN or
GPTQ) to round U.  The proximal operator of the group l-infinity term is
computed by projecting onto the l1 ball of radius r = alpha / lambda_max(H).
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from ..utils.linalg_warmup import torch_linalg_eigvalsh
from ..utils.p2p import safe_move_to


_AUTO_ALPHA_PER_CHANNEL = 1e-3
_AUTO_ALPHA_PER_GROUP = 1e-4
# Limit the input backing the sort and projection temporaries per call.
_PROX_BATCH_BYTES = 8 * 1024 * 1024
# Bound each work plane and finiteness mask per call.
_WORK_CHUNK_BYTES = 8 * 1024 * 1024
_FINITE_CHECK_BYTES = 4 * 1024 * 1024


def resolve_magr_alpha(alpha: Optional[float], group_size: int, columns: int) -> float:
    """Resolve ``None`` to the paper's per-channel or per-group default.

    ``group_size <= 0`` and ``group_size >= columns`` both mean one group per
    output row (per-channel); every narrower grouping uses the grouped
    coefficient.
    """

    if alpha is not None:
        return float(alpha)
    if group_size is None or group_size <= 0 or group_size >= columns:
        return _AUTO_ALPHA_PER_CHANNEL
    return _AUTO_ALPHA_PER_GROUP


def _validate_group_size(group_size: int, columns: int) -> int:
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"MagR: `group_size` must be an integer, got {group_size!r}.")
    if group_size <= 0:
        return columns
    if group_size > columns:
        return columns
    return group_size


def prox_l_infinity(
    values: torch.Tensor,
    radius: float,
    *,
    batched_groups: bool = False,
) -> torch.Tensor:
    """Proximal operator of ``radius * ||.||_inf`` along the last dimension.

    For a row ``v`` the proximal point is ``v - Proj_{||.||_1 <= r}(v)``:
    zero when ``||v||_1 <= r``, otherwise the projection clips each magnitude
    by the l1-ball threshold ``theta``.  ``radius <= 0`` is the identity.
    With ``batched_groups``, the first axis indexes complete column groups.
    """

    if values.numel() == 0:
        return values.clone()
    radius = float(radius)
    if radius <= 0.0:
        return values.clone()

    width = values.shape[-1]
    sorted_abs = torch.sort(values.abs(), dim=-1, descending=True, stable=True).values
    # A finite radius can exceed the dtype limit while still being smaller
    # than the row's L1 mass. Scale both sides by the same power of two
    # and restore only the threshold so small input values stay intact.
    limit = torch.finfo(values.dtype).max
    scale = 1
    if radius > limit:
        if radius >= width * limit:
            return torch.zeros_like(values)
        scale = 1 << (width - 1).bit_length()
        sorted_abs.div_(scale)
        radius /= scale
    positions = torch.arange(1, width + 1, dtype=sorted_abs.dtype, device=sorted_abs.device)
    # The mass above each candidate clip is g_j = sum_i<=j (a_i - a_j).
    # Accumulate differences between adjacent candidates to avoid overflowing
    # a prefix sum of large, nearly equal magnitudes.
    memory_format = torch.contiguous_format if batched_groups else torch.preserve_format
    margins = torch.zeros_like(sorted_abs, memory_format=memory_format)
    margins[..., 1:] = (sorted_abs[..., :-1] - sorted_abs[..., 1:]) * positions[:-1]
    if batched_groups:
        # The scan can change its addition order with the row count. Keep
        # each group's original scan shape to preserve downstream rounding.
        for group in margins.unbind(0):
            group.cumsum_(dim=-1)
    else:
        margins.cumsum_(dim=-1)
    last = torch.where(margins < radius, positions, 0.0)
    rho = last.max(dim=-1).values.clamp_min_(1.0)
    index = (rho - 1.0).long().unsqueeze(-1)
    margin = margins.gather(-1, index).squeeze(-1)
    boundary = sorted_abs.gather(-1, index).squeeze(-1)
    theta = (boundary - (radius - margin) / rho).clamp_min_(0.0).unsqueeze(-1)
    if scale != 1:
        theta.mul_(scale)
    return values.clamp(min=-theta, max=theta)


def _work_chunk_rows(columns: int, dtype: torch.dtype) -> int:
    """Maximum output rows whose work plane fits ``_WORK_CHUNK_BYTES``."""

    row_bytes = max(1, columns * torch.empty(0, dtype=dtype).element_size())
    return max(1, _WORK_CHUNK_BYTES // row_bytes)


def _all_finite(tensor: torch.Tensor) -> bool:
    """Check finiteness without allocating a full-size boolean plane."""

    if tensor.numel() == 0:
        return True
    if tensor.ndim != 2:
        return bool(torch.isfinite(tensor).all())
    rows, columns = tensor.shape
    step = max(1, _FINITE_CHECK_BYTES // max(1, columns))
    for start in range(0, rows, step):
        if not bool(torch.isfinite(tensor[start : start + step]).all()):
            return False
    return True


def _apply_grouped_prox_(values: torch.Tensor, group_size: int, radius: float) -> None:
    """Replace every contiguous input group with its proximal point."""

    columns = values.shape[-1]
    rows = values.shape[0] if values.ndim > 1 else 1
    width = columns if group_size <= 0 else min(int(group_size), columns)
    element_size = values.element_size()
    if width >= columns:
        step = max(1, _PROX_BATCH_BYTES // max(1, columns * element_size))
        for start in range(0, rows, step):
            block = values[start : start + step]
            block.copy_(prox_l_infinity(block, radius))
        return

    # Split only the last axis so even strided blocks alias the original storage.
    groups, tail = divmod(columns, width)
    full = values[..., : groups * width].unflatten(-1, (groups, width)).movedim(-2, 0)
    group_bytes = full.nbytes // groups
    if group_bytes > _PROX_BATCH_BYTES:
        # A single group can exceed the budget when the group is wide or the
        # output chunk is tall. Keep each projection's temporaries bounded.
        row_step = max(1, _PROX_BATCH_BYTES // max(1, width * element_size))
        for group in range(groups):
            for start in range(0, rows, row_step):
                block = full[group : group + 1, start : start + row_step]
                block.copy_(prox_l_infinity(block, radius, batched_groups=True))
    else:
        batch_size = max(1, _PROX_BATCH_BYTES // max(1, group_bytes))
        for block in full.split(batch_size, dim=0):
            block.copy_(prox_l_infinity(block, radius, batched_groups=True))
    if tail:
        tail_values = values[..., -tail:]
        step = max(1, _PROX_BATCH_BYTES // max(1, tail * element_size))
        for start in range(0, rows, step):
            block = tail_values[start : start + step]
            block.copy_(prox_l_infinity(block, radius))


@torch.no_grad()
def magr_preprocess(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    alpha: float,
    iterations: int,
    group_size: int = -1,
    hessian_scale: float = 1.0,
    work_dtype: torch.dtype = torch.float32,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """Return the MagR-preprocessed copy of ``weight``.

    Args:
        weight: ``[output_rows, input_columns]`` source weights.
        hessian: ``[input_columns, input_columns]`` captured Hessian.  GPT-QModel
            captures ``(2 / nsamples) * X^T X``; pass ``hessian_scale=nsamples /
            2`` so ``hessian * hessian_scale`` is the paper's ``H = X^T X``.
        alpha: Coefficient of the paper's group l-infinity regularizer, in the
            original ``H = X^T X`` objective units.
        iterations: Number of proximal-gradient iterations.
        group_size: ``-1`` (or ``<= 0``) means one group per output row; a
            positive value partitions each row into contiguous input groups.
        hessian_scale: Multiplier converting ``hessian`` to the paper's
            ``H = X^T X`` units.
        work_dtype: ``float32`` or ``float64`` for the solver.
        device: Optional solver device; ``None`` follows the Hessian device.

    The returned tensor has the source ``weight``'s dtype and device.  A
    zero Hessian, non-positive ``alpha`` or zero iterations leave the weights
    unchanged.
    """

    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError("MagR: `weight` must be a 2-D tensor.")
    if not torch.is_tensor(hessian) or hessian.ndim != 2:
        raise ValueError("MagR: `hessian` must be a 2-D tensor.")
    _, columns = weight.shape
    if hessian.shape != (columns, columns):
        raise ValueError(f"MagR: `hessian` shape {tuple(hessian.shape)} does not match weight columns {columns}.")
    if work_dtype not in (torch.float32, torch.float64):
        raise ValueError("MagR: `work_dtype` must be float32 or float64.")
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("MagR: `alpha` must be finite.")
    if alpha < 0.0:
        raise ValueError("MagR: `alpha` must be non-negative.")
    hessian_scale = float(hessian_scale)
    if not math.isfinite(hessian_scale) or hessian_scale <= 0.0:
        raise ValueError("MagR: `hessian_scale` must be positive and finite.")
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise ValueError("MagR: `iterations` must be an integer.")
    if iterations < 0:
        raise ValueError("MagR: `iterations` must be non-negative.")
    width = _validate_group_size(group_size, columns)

    if not _all_finite(weight):
        raise ValueError("MagR received non-finite weight values.")
    if not _all_finite(hessian):
        raise ValueError("MagR received non-finite Hessian values.")

    if iterations == 0 or alpha == 0.0 or weight.numel() == 0:
        return weight.detach().clone()

    compute_device = hessian.device if device is None or device == "auto" else device
    h = safe_move_to(hessian, compute_device, dtype=work_dtype)
    if h is not hessian and not _all_finite(h):
        raise ValueError("MagR received non-finite values after dtype conversion.")

    rows, _ = weight.shape
    chunk_rows = _work_chunk_rows(columns, work_dtype)
    work_element = torch.empty(0, dtype=work_dtype).element_size()
    if weight.element_size() > work_element:
        # Narrowing casts can overflow to non-finite before the solver runs.
        for start in range(0, rows, chunk_rows):
            chunk = safe_move_to(weight[start : start + chunk_rows], compute_device, dtype=work_dtype)
            if not _all_finite(chunk):
                raise ValueError("MagR received non-finite values after dtype conversion.")

    eigenvalues = torch_linalg_eigvalsh(h)
    lambda_max = eigenvalues[-1]
    if not bool(torch.isfinite(lambda_max)):
        raise ValueError("MagR Hessian eigenvalue is non-finite.")
    if float(lambda_max) <= 0.0:
        if bool(torch.count_nonzero(h) == 0):
            # A zero Hessian carries no calibration signal: skip preprocessing
            # and preserve the source weight.
            return weight.detach().clone()
        raise ValueError(f"MagR requires a positive largest Hessian eigenvalue; got {float(lambda_max)!r}.")
    # Normalize before multiplication and subtract the weights before the
    # GEMM. This evaluates the gradient in the paper's order without large
    # intermediate products or loss of the small residual to cancellation.
    radius = (alpha / hessian_scale) / float(lambda_max)
    h = h / lambda_max if h is hessian else h.div_(lambda_max)

    result = torch.empty_like(weight)
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        w0 = safe_move_to(weight[start:stop], compute_device, dtype=work_dtype)
        u = w0.clone()
        delta = torch.empty_like(w0)
        for _ in range(iterations):
            torch.sub(u, w0, out=delta)
            # In-place addmm keeps the configured precision under autocast.
            u.addmm_(delta, h, alpha=-1.0)
            _apply_grouped_prox_(u, width, radius)
        del delta, w0

        out = safe_move_to(u, weight.device, dtype=weight.dtype)
        if not _all_finite(out):
            raise ValueError("MagR produced non-finite weights after preprocessing.")
        result[start:stop].copy_(out)
        del out, u

    del h
    return result
