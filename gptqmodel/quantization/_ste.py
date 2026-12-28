# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Shared straight-through estimators for learned quantizers."""

import torch


class _RoundSTE(torch.autograd.Function):
    """Round with a straight-through gradient of exactly one.

    The forward uses a single rounding kernel and preserves infinities through
    rounding so the subsequent code clamp can saturate them.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x.round()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


class _ClampSTE(torch.autograd.Function):
    """Clamp with a straight-through gradient of exactly one.

    This is the autograd-node form of ``(x.clamp(min, max) - x).detach() + x``: the
    forward value is the plain clamp and the backward is a pure pass-through.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, min_value, max_value) -> torch.Tensor:
        return x.clamp(min_value, max_value)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Apply a straight-through round so gradients flow through quantization."""
    return _RoundSTE.apply(x)


def clamp_ste(
    x: torch.Tensor,
    min_value: float | int | torch.Tensor | None = None,
    max_value: float | int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Clamp with a straight-through estimator to stabilize learned qparams."""
    return _ClampSTE.apply(x, min_value, max_value)
