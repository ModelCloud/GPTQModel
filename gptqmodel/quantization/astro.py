# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Astro: activation-guided structured regularization before quantization.

Clean-room implementation of the proximal weight reconstruction described in
``Astro: Activation-guided Structured Regularization for Outlier-Robust LLM
Post-Training Quantization`` (arXiv:2602.07596v1).  Astro keeps the downstream
GPTQ or RTN checkpoint layout unchanged and only replaces the working weight
with a regularization-adjusted copy.

For a weight matrix ``W0`` with input columns split into contiguous groups
``G_k`` and a calibration Hessian ``H = X^T X``, the objective is

    J(W) = 1/2 tr((W - W0) H (W - W0)^T)
           + beta * sum_j sum_k alpha_k ||W[j, G_k]||_inf

with ``alpha_k = ||X[:, G_k]||_F / mean_i ||X[:, G_i]||_F``.  Each iteration
takes a gradient step with the largest-eigenvalue step size and then applies
the group-wise l-infinity proximal operator through an l1-ball projection.
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch

from ..utils.linalg_warmup import torch_linalg_eigvalsh
from ..utils.p2p import safe_move_to
from ..utils.torch import as_torch_device


# Bound the solver work plane and projection scratch per call.  The paper's
# Hessian and spectrum remain full-size because every row consumes them.
_WORK_CHUNK_BYTES = 8 * 1024 * 1024
_PROX_BATCH_BYTES = 8 * 1024 * 1024
_FINITE_CHECK_BYTES = 4 * 1024 * 1024


def _validate_group_size(group_size: int, columns: int) -> int:
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"Astro: `group_size` must be an integer, got {group_size!r}.")
    if group_size <= 0:
        return columns
    if group_size > columns:
        return columns
    return group_size


def _work_chunk_rows(columns: int, dtype: torch.dtype) -> int:
    row_bytes = max(1, columns * torch.empty(0, dtype=dtype).element_size())
    return max(1, _WORK_CHUNK_BYTES // row_bytes)


def _all_finite(tensor: torch.Tensor) -> bool:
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


def _group_alpha(hessian_diagonal: torch.Tensor, width: int) -> torch.Tensor:
    """Return the paper's per-group alpha coefficients in FP64.

    ``width`` is the effective group width.  A partial tail group is included
    in the group count ``K`` even when its activation energy is zero.
    """

    columns = hessian_diagonal.numel()
    if width >= columns:
        return torch.ones(1, dtype=torch.float64, device=hessian_diagonal.device)
    groups, tail = divmod(columns, width)
    sums = hessian_diagonal[: groups * width].reshape(groups, width).sum(dim=-1)
    parts = [sums]
    if tail:
        parts.append(hessian_diagonal[groups * width :].sum().reshape(1))
    group_sums = torch.cat(parts)
    amplitudes = torch.sqrt(torch.clamp(group_sums, min=0.0))
    mean = amplitudes.mean()
    if float(mean) <= 0.0:
        return torch.zeros_like(amplitudes)
    return amplitudes / mean


def prox_l_infinity_groups(
    values: torch.Tensor,
    radii: Union[torch.Tensor, float],
) -> torch.Tensor:
    """Proximal operator of per-group ``radius * ||.||_inf`` on the last axis.

    The last axis is one group.  ``radii`` is either a scalar or a tensor
    broadcastable to the leading axes with a trailing singleton dimension.
    For a 3-D input, ambiguous two-axis radii index the leading axes.
    Use shape [1, groups, 1] to share group radii across equal-sized rows.
    The returned tensor is a new tensor with the same dtype and device as
    ``values``.  Prefix sums are accumulated in FP64 and the descending sort is
    stable so equal magnitudes resolve deterministically.
    """

    if values.numel() == 0:
        return values.clone()
    radius64 = torch.as_tensor(radii, device=values.device, dtype=torch.float64)
    if radius64.ndim == 0:
        if float(radius64) <= 0.0:
            return values.clone()
    else:
        if (
            radius64.ndim == 1
            and values.ndim >= 2
            and radius64.numel() == values.shape[-2]
        ):
            radius64 = radius64.reshape(*([1] * (values.ndim - 2)), -1, 1)
        elif radius64.ndim == values.ndim - 1 and all(
            size in (1, target) for size, target in zip(radius64.shape, values.shape[:-1])
        ):
            # Prefer leading-axis radii when both interpretations fit.
            # Otherwise [groups, 1] broadcasts directly over the rows.
            radius64 = radius64.unsqueeze(-1)
        if radius64.shape[-1] != 1:
            raise ValueError("Astro: `radii` must be scalar or end with a singleton dimension.")
        radius64 = radius64.expand(*values.shape[:-1], 1)

    # Sort in the input dtype so an FP32 experiment keeps its ordering, then
    # accumulate the active-set prefix sums in FP64 as the specification asks.
    magnitudes = values.abs()
    sorted_abs = torch.sort(magnitudes, dim=-1, descending=True, stable=True).values
    sorted64 = sorted_abs.to(torch.float64)
    if values.dtype == torch.float64:
        # Leave room for both the largest prefix sum and the active-set product.
        # Each group scales independently, so ordinary and tiny groups keep
        # their original precision even beside groups near FP64 overflow.
        limit = torch.finfo(torch.float64).max / (2 * values.shape[-1])
        scale = sorted64[..., :1].clamp_min(limit).div_(limit)
        sorted64.div_(scale)
        radius64 = radius64 / scale
    positions = torch.arange(
        1, values.shape[-1] + 1, dtype=torch.float64, device=values.device
    )
    prefix = sorted64.cumsum(dim=-1)
    active = positions * sorted64 > prefix - radius64
    rho = torch.where(active, positions, 0.0).max(dim=-1).values.clamp_min_(1.0)
    index = (rho - 1.0).long().unsqueeze(-1)
    boundary_mass = prefix.gather(-1, index)
    theta = ((boundary_mass - radius64) / rho.unsqueeze(-1)).clamp_min_(0.0)
    if values.dtype == torch.float64:
        theta.mul_(scale)
    theta_work = theta.to(values.dtype)
    clipped = torch.maximum(torch.minimum(values, theta_work), -theta_work)
    keep = (radius64 <= 0.0).expand_as(values)
    return torch.where(keep, values, clipped)


def _apply_grouped_prox_(values: torch.Tensor, group_size: int, radii: torch.Tensor) -> None:
    """Replace every contiguous input group with its Astro proximal point."""

    columns = values.shape[-1]
    rows = values.shape[0] if values.ndim > 1 else 1
    width = columns if group_size <= 0 else min(int(group_size), columns)
    element_size = values.element_size()

    if width >= columns:
        radius = radii[0] if radii.numel() == 1 else radii
        # The projection holds the input, a same-dtype sorted copy and FP64
        # prefix/active-set temporaries; budget all of them together.
        bytes_per_row = columns * (2 * element_size + 17)
        step = max(1, _PROX_BATCH_BYTES // max(1, bytes_per_row))
        for start in range(0, rows, step):
            block = values[start : start + step]
            block.copy_(prox_l_infinity_groups(block, radius))
        return

    groups, tail = divmod(columns, width)
    full = values[..., : groups * width].unflatten(-1, (groups, width))
    full_radii = radii[:groups].reshape(1, groups, 1)
    full_row_bytes = max(1, groups * width * (2 * element_size + 17))
    step = max(1, _PROX_BATCH_BYTES // full_row_bytes)
    for start in range(0, rows, step):
        block = full[start : start + step]
        block.copy_(prox_l_infinity_groups(block, full_radii))
    if tail:
        tail_values = values[..., -tail:]
        tail_radius = radii[groups]
        tail_step = max(1, _PROX_BATCH_BYTES // max(1, tail * (2 * element_size + 17)))
        for start in range(0, rows, tail_step):
            block = tail_values[start : start + tail_step]
            block.copy_(prox_l_infinity_groups(block, tail_radius))


@torch.no_grad()
def astro_preprocess(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    beta: float,
    iterations: int,
    group_size: int = -1,
    hessian_scale: float = 1.0,
    work_dtype: torch.dtype = torch.float32,
    device: Optional[Union[torch.device, str]] = None,
) -> torch.Tensor:
    """Return the Astro-preprocessed copy of ``weight``.

    Args:
        weight: ``[output_rows, input_columns]`` source weights.
        hessian: ``[input_columns, input_columns]`` captured Hessian.  GPT-QModel
            captures ``(2 / nsamples) * X^T X``; pass ``hessian_scale=nsamples /
            2`` so the ``beta`` argument keeps the paper's ``H = X^T X`` units.
        beta: Regularization strength in the paper's original objective units.
        iterations: Number of proximal-gradient iterations (paper: 200).
        group_size: ``-1`` (or ``<= 0``) means one group per output row; a
            positive value partitions each row into contiguous input groups.
        hessian_scale: Multiplier converting ``hessian`` to the paper's ``H``.
        work_dtype: ``float32`` or ``float64`` for the iteration arithmetic.
        device: Optional solver device; ``None`` follows the Hessian device.
            MPS requests use CPU for the solver's FP64 operations.

    The returned tensor has the source ``weight``'s dtype and device.  A zero
    Hessian, non-positive ``beta`` or zero iterations leave the weights
    unchanged.
    """

    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError("Astro: `weight` must be a 2-D tensor.")
    if not torch.is_tensor(hessian) or hessian.ndim != 2:
        raise ValueError("Astro: `hessian` must be a 2-D tensor.")
    _, columns = weight.shape
    if hessian.shape != (columns, columns):
        raise ValueError(
            f"Astro: `hessian` shape {tuple(hessian.shape)} does not match weight columns {columns}."
        )
    if work_dtype not in (torch.float32, torch.float64):
        raise ValueError("Astro: `work_dtype` must be float32 or float64.")
    beta = float(beta)
    if not math.isfinite(beta):
        raise ValueError("Astro: `beta` must be finite.")
    if beta < 0.0:
        raise ValueError("Astro: `beta` must be non-negative.")
    hessian_scale = float(hessian_scale)
    if not math.isfinite(hessian_scale) or hessian_scale <= 0.0:
        raise ValueError("Astro: `hessian_scale` must be positive and finite.")
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise ValueError("Astro: `iterations` must be an integer.")
    if iterations < 0:
        raise ValueError("Astro: `iterations` must be non-negative.")
    width = _validate_group_size(group_size, columns)

    if not _all_finite(weight):
        raise ValueError("Astro received non-finite weight values.")
    if not _all_finite(hessian):
        raise ValueError("Astro received non-finite Hessian values.")

    if iterations == 0 or beta == 0.0 or weight.numel() == 0:
        return weight.detach().clone()

    compute_device = hessian.device if device is None or device == "auto" else as_torch_device(device)
    if compute_device.type == "mps":
        compute_device = torch.device("cpu")
    hessian64 = safe_move_to(hessian, compute_device, dtype=torch.float64)
    diagonal = torch.diagonal(hessian64)
    diagonal_total = float(diagonal.sum())
    if diagonal_total == 0.0:
        if bool(torch.count_nonzero(hessian) == 0):
            return weight.detach().clone()
        raise ValueError("Astro requires a positive-semidefinite Hessian with nonzero diagonal.")

    eigenvalues = torch_linalg_eigvalsh(hessian64)
    lambda_max = eigenvalues[-1]
    if not bool(torch.isfinite(eigenvalues).all()) or not bool(torch.isfinite(lambda_max)):
        raise ValueError("Astro Hessian eigenvalue is non-finite.")
    if float(lambda_max) <= 0.0:
        raise ValueError(
            f"Astro requires a positive largest Hessian eigenvalue; got {float(lambda_max)!r}."
        )

    if not math.isfinite(diagonal_total):
        # A finite PSD matrix can have a trace larger than FP64. A common
        # scale cancels in the amplitude ratios and bounds every group sum.
        diagonal = diagonal / (2 * columns)
    alpha = _group_alpha(diagonal, width)
    if float(alpha.sum()) == 0.0:
        return weight.detach().clone()
    radii = ((beta / hessian_scale) / float(lambda_max)) * alpha
    if not bool(torch.isfinite(radii).all()):
        raise ValueError("Astro produced non-finite regularization radii.")
    del eigenvalues, diagonal

    # The spectrum can exceed the iteration dtype even when every entry fits.
    # Normalize before narrowing to preserve the Hessian feedback in that case.
    hessian64 = (
        hessian64 / lambda_max if hessian64 is hessian else hessian64.div_(lambda_max)
    )
    h = hessian64.to(dtype=work_dtype)
    del hessian64
    if not _all_finite(h):
        raise ValueError("Astro produced non-finite normalized Hessian values.")

    rows, _ = weight.shape
    chunk_rows = _work_chunk_rows(columns, work_dtype)
    work_element = torch.empty(0, dtype=work_dtype).element_size()
    if weight.element_size() > work_element:
        for start in range(0, rows, chunk_rows):
            chunk = safe_move_to(weight[start : start + chunk_rows], compute_device, dtype=work_dtype)
            if not _all_finite(chunk):
                raise ValueError("Astro received non-finite values after weight dtype conversion.")

    result = torch.empty_like(weight)
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        w0 = safe_move_to(weight[start:stop], compute_device, dtype=work_dtype)
        u = w0.clone()
        delta = torch.empty_like(w0)
        for _ in range(iterations):
            torch.sub(u, w0, out=delta)
            u.addmm_(delta, h, alpha=-1.0)
            _apply_grouped_prox_(u, width, radii)
        del delta, w0

        out = safe_move_to(u, weight.device, dtype=weight.dtype)
        if not _all_finite(out):
            raise ValueError("Astro produced non-finite weights after preprocessing.")
        result[start:stop].copy_(out)
        del out, u

    del h
    return result
