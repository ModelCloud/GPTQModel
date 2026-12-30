# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Range-safe Torch Walsh-Hadamard butterfly primitives.

The unnormalized butterfly can grow by the block width before the final
``1 / sqrt(block)`` normalization.  A finite row whose normalized projection
fits in the dtype can therefore overflow an intermediate.  These helpers keep
the ordinary rounding path untouched and, only for rows whose peak can
overflow, apply an exact power-of-two pre-scale before the butterfly and the
matching post-scale after it.
"""

from __future__ import annotations

import math

import torch


def butterfly_inplace(rows: torch.Tensor, block: int) -> None:
    """Apply the unnormalized butterfly in place.

    ``rows`` must have last dimension ``block``.  Leading dimensions may be
    non-contiguous; the butterfly only splits and rewrites the last dimension.
    """

    h = 1
    while h < block:
        step = rows.view(*rows.shape[:-1], block // (2 * h), 2, h)
        a = step[..., 0, :]
        b = step[..., 1, :]
        old_a = a.clone()
        a.add_(b)
        b.neg_()
        b.add_(old_a)
        del old_a
        h *= 2


def butterfly_functional(x: torch.Tensor, block: int) -> torch.Tensor:
    """Functional unnormalized butterfly along a last dimension of ``block``."""

    if x.numel() == 0:
        return x
    shape = x.shape
    y = x.reshape(-1, block)
    h = 1
    while h < block:
        y = y.reshape(y.shape[0], block // (2 * h), 2, h)
        left = y[..., 0, :]
        right = y[..., 1, :]
        y = torch.stack((left + right, left - right), dim=-2).reshape(y.shape[0], block)
        h *= 2
    return y.reshape(shape)


def row_scales(rows: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-row ``(pre, post)`` power-of-two scales for ``rows[..., block]``.

    ``pre`` is ``2**-ceil(log2(block))`` and ``post`` is its exact inverse for
    rows whose peak could overflow the unnormalized butterfly; ordinary rows
    get exact ``1.0`` so their arithmetic is unchanged.
    """

    leading = rows.shape[:-1]
    if rows.numel() == 0 or not rows.is_floating_point():
        ones = torch.ones(leading, dtype=rows.dtype, device=rows.device)
        return ones, ones

    if rows.device.type in ("cpu", "cuda"):
        low, high = torch.aminmax(rows, dim=-1)
        peak = torch.maximum(-low, high)
    else:
        peak = rows.abs().amax(dim=-1)

    limit = torch.finfo(rows.dtype).max / block
    wide = peak >= limit
    exponent = (block - 1).bit_length()
    pre_value = math.ldexp(1.0, -exponent)
    post_value = math.ldexp(1.0, exponent)
    ones = torch.ones_like(peak)
    pre = torch.where(wide, torch.full_like(peak, pre_value), ones)
    post = torch.where(wide, torch.full_like(peak, post_value), ones)
    return pre, post


def scale_rows(rows: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Broadcast per-row ``scale`` over the last (block) dimension of ``rows``."""

    return rows * scale.unsqueeze(-1)
