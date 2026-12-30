# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Feature reductions with explicit axis and gain semantics for model ports."""

import torch
from torch.nn import functional as F

from .norm import offset_rms, scaled_rms


def delta_rms_norm(x, gate, weight, eps, *, zero_centered, activation):
    normalize = offset_rms if zero_centered else scaled_rms
    values = normalize(x.float(), weight, eps)
    if gate is not None:
        values = values * (F.silu(gate.float()) if activation == "silu" else torch.sigmoid(gate.float()))
    return values.to(x.dtype)


def masked_group_norm(x, mask, weight, bias):
    """Compute one statistic per example over channels and valid frames."""
    stats = x.float().masked_fill(~mask, 0)
    count = mask.sum(-1, keepdim=True).clamp_min(1) * x.shape[1]
    mean = stats.sum((1, 2), keepdim=True) / count
    centered = (stats - mean).masked_fill(~mask, 0)
    var = centered.square().sum((1, 2), keepdim=True) / count
    y = (centered * torch.rsqrt(var + 1e-5)).to(x.dtype)
    return (y * weight[None, :, None] + bias[None, :, None]).masked_fill(~mask, 0)


def global_response_norm(tokens, weight, bias):
    """Normalize token-axis response relative to the mean over channels."""
    response = torch.linalg.vector_norm(tokens, dim=1, keepdim=True)
    relative = response / (response.mean(dim=-1, keepdim=True) + 1e-6)
    return tokens + (weight.flatten() * (tokens * relative) + bias.flatten())


def frozen_batch_norm(pixels, weight, bias, running_mean, running_var):
    """Use checkpoint statistics and preserve native parameter promotion."""
    scale = weight * torch.rsqrt(running_var + 1e-5)
    offset = bias - running_mean * scale
    return pixels * scale[None, :, None, None] + offset[None, :, None, None]


def waveform_unit_norm(vector, length=None, padding_value=0.0):
    """Use the unpadded prefix for NumPy statistics and restore padding."""
    import numpy as np

    samples = vector[:length]
    result = (vector - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    if length is not None and length < result.shape[0]:
        result[length:] = padding_value
    return result
