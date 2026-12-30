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

    rows = rows.detach()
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


def hadamard_functional(rows: torch.Tensor, block: int, divide: bool) -> torch.Tensor:
    """Apply the normalized butterfly without writing into its input."""

    pre, post = row_scales(rows, block)
    y = rows * pre.unsqueeze(-1)
    h = 1
    while h < block:
        step = y.reshape(*rows.shape[:-1], block // (2 * h), 2, h)
        left = step[..., 0, :]
        right = step[..., 1, :]
        y = torch.stack((left + right, left - right), dim=-2).reshape(rows.shape)
        h *= 2
    # FITQ multiplies by the reciprocal, while Tetra divides by the norm.
    norm = math.sqrt(block)
    y = y / norm if divide else y * (1.0 / norm)
    return y * post.unsqueeze(-1)


class HadamardAutograd(torch.autograd.Function):
    """The normalized Hadamard is its own adjoint."""

    generate_vmap_rule = True

    @staticmethod
    def forward(rows: torch.Tensor, block: int, divide: bool) -> torch.Tensor:
        return hadamard_functional(rows, block, divide)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, ctx.block, ctx.divide = inputs

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        # The cotangent needs its own range check. Backpropagating through
        # the primal's post-scale can overflow before reaching the butterfly.
        return HadamardAutograd.apply(grad, ctx.block, ctx.divide), None, None


class _EagerHadamard(HadamardAutograd):
    @staticmethod
    def jvp(ctx, tangent: torch.Tensor, _block, _divide):
        # The tangent can have a different dynamic range from the primal.
        return _EagerHadamard.apply(tangent, ctx.block, ctx.divide)


def hadamard_autograd(rows: torch.Tensor, block: int, divide: bool) -> torch.Tensor:
    # Dynamo rejects custom jvp methods even when tracing reverse mode only.
    if torch.compiler.is_compiling():
        return HadamardAutograd.apply(rows, block, divide)
    return _EagerHadamard.apply(rows, block, divide)
