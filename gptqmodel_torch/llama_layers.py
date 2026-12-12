# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Llama feed-forward and normalization layers for dense and packed projections."""

import torch
from torch import nn

from .nn import rms_norm, rms_norm_with_float32_gain


def clamped_glu(gate, up, activation, limit):
    return activation(gate.clamp(max=limit)) * up.clamp(-limit, limit)


def swiglu_oai(gate, up, alpha, limit):
    gate = gate.clamp(max=limit)
    return (gate * (alpha * gate).sigmoid()) * (up.clamp(-limit, limit) + 1)


class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        return self.weight * rms_norm(hidden_states, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Float32GainRMSNorm(nn.Module):
    """Apply the learned gain in float32 before restoring the activation dtype."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        return rms_norm_with_float32_gain(hidden_states, self.weight, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def gate_up_product(gate, up, *, post_activation_limit=None):
    if post_activation_limit is not None:
        gate = gate.clamp(max=post_activation_limit)
        up = up.clamp(-post_activation_limit, post_activation_limit)
    return gate * up


class GatedMLP(nn.Module):
    """Register the canonical ``gate``/``up``/``down`` projections with the caller's linear factory."""

    def __init__(self, hidden_size, intermediate_size, *, bias, linear, down_bias=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate = linear(hidden_size, intermediate_size, bias=bias)
        self.up = linear(hidden_size, intermediate_size, bias=bias)
        self.down = linear(intermediate_size, hidden_size, bias=bias if down_bias is None else down_bias)

    def _gate_up_product(self, x, activation, *, post_activation_limit=None):
        gate = activation(self.gate(x))
        up = self.up(x)
        return gate_up_product(gate, up, post_activation_limit=post_activation_limit)

    def forward(self, x, activation, *, post_activation_limit=None):
        return self.down(self._gate_up_product(x, activation, post_activation_limit=post_activation_limit))


class TwoProjectionMLP(nn.Module):
    """Bias-configurable ``up``/``down`` projections with a caller-owned activation."""

    act_fn: nn.Module

    def __init__(self, hidden_size, intermediate_size, *, bias, linear):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.up = linear(hidden_size, intermediate_size, bias=bias)
        self.down = linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x):
        return self.down(self.act_fn(self.up(x)))
