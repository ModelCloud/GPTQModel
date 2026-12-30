# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared normalization policies for decoder layers and grouped scan outputs."""

from enum import Enum

import torch
from torch import nn
from torch.nn import functional as F

from .nn import inverse_rms, rms_norm, rms_norm_with_float32_gain


class GainOrder(Enum):
    ROUND_BEFORE_GAIN = "round_before_gain"
    ROUND_AFTER_GAIN = "round_after_gain"


def _round_before_gain(x, weight, eps):
    # A wider checkpoint gain deliberately promotes the product.
    return weight * rms_norm(x, eps)


_GAIN_FUNCTIONS = {
    GainOrder.ROUND_BEFORE_GAIN: _round_before_gain,
    GainOrder.ROUND_AFTER_GAIN: rms_norm_with_float32_gain,
}


class RMSNorm(nn.Module):
    """Bind the model's gain order once, without adding checkpoint fields."""

    gain_order = GainOrder.ROUND_BEFORE_GAIN

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self._normalize = _GAIN_FUNCTIONS[self.gain_order]

    def forward(self, hidden_states):
        return self._normalize(hidden_states, self.weight, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


def scan_gate_output(scan, gate, normalize, output_dtype):
    """Keep the scan accumulator wide until the gate and normalization finish."""
    return normalize(scan.flatten(-2), gate).to(output_dtype)


def gated_rms_norm(
    hidden_states, gate, weight, group_size, epsilon, *, norm_before_gate=False, round_before_weight=False
):
    x = hidden_states.float()
    if gate is not None and not norm_before_gate:
        x = x * F.silu(gate.float())
    grouped = x.unflatten(-1, (-1, group_size))
    normalized = grouped * inverse_rms(grouped, epsilon)
    flattened = normalized.flatten(-2)
    if round_before_weight:
        flattened = flattened.to(hidden_states.dtype)
    result = weight * flattened
    if gate is not None and norm_before_gate:
        result = result * F.silu(gate.float())
    return result.to(hidden_states.dtype)
