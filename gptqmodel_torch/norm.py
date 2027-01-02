# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared normalization policies for decoder layers and grouped scan outputs."""

from contextlib import nullcontext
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
    initialize_unit_gain = True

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


def pre_norm_residual(hidden, norm, residual_in_fp32):
    """Cast only the norm branch to its gain dtype. Preserve the source residual."""
    signal = norm(hidden.to(norm.weight.dtype))
    residual = hidden.float() if residual_in_fp32 else hidden
    return signal, residual


def scan_precision(signal):
    """Prevent autocast from narrowing explicit FP32 state contractions."""
    device = signal.device.type
    if device != "meta" and torch.is_autocast_enabled(device):
        return torch.autocast(device, enabled=False)
    return nullcontext()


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


def center_last(values):
    return values - values.mean(-1, keepdim=True)


def normalize_rms(values, eps):
    """RMS reduction in the caller's chosen compute dtype, without output rounding."""
    return values * inverse_rms(values, eps)


def scaled_rms(x, weight, eps, *, out_dtype=None):
    """Apply optional FP32 gain before an explicit output cast."""
    normalized = normalize_rms(x.float(), eps)
    if weight is not None:
        normalized = normalized * weight.float()
    return normalized.to(x.dtype if out_dtype is None else out_dtype)


def offset_rms(x, weight, eps, *, group_size=None):
    values = x.float()
    if group_size is not None:
        values = values.unflatten(-1, (-1, group_size))
    normalized = normalize_rms(values, eps)
    if group_size is not None:
        normalized = normalized.flatten(-2)
    return (normalized * (1.0 + weight.float())).to(x.dtype)


def l2_norm(values, dim=-1, eps=1e-6):
    """Sum squares in operand precision. Callers choose any upcast explicitly."""
    return values * torch.rsqrt(values.square().sum(dim=dim, keepdim=True) + eps)


def layer_norm_fp32(x, weight, bias, eps):
    """Keep both the reduction and the affine result in FP32."""
    values = x.float()
    mean = values.mean(-1, keepdim=True)
    variance = (values - mean).square().mean(-1, keepdim=True)
    return (values - mean) * torch.rsqrt(variance + eps) * weight.float() + bias.float()


def channel_layer_norm(x, weight, bias, eps):
    """NCHW channel reduction using division by the rounded standard deviation."""
    mean = x.mean(1, keepdim=True)
    variance = (x - mean).pow(2).mean(1, keepdim=True)
    normalized = (x - mean) / torch.sqrt(variance + eps)
    return weight.unsqueeze(-1).unsqueeze(-1) * normalized + bias.unsqueeze(-1).unsqueeze(-1)


def cumulative_group_norm(values, eps):
    """Use running frame statistics on [batch, time, frequency, channels]."""
    count = torch.ones_like(values).sum((2, 3), keepdim=True).cumsum(1).clamp_min(1)
    mean = values.sum((2, 3), keepdim=True).cumsum(1) / count
    centered = values - mean
    variance = centered.square().sum((2, 3), keepdim=True).cumsum(1) / count
    return centered * (variance + eps).rsqrt()
