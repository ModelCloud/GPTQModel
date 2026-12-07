# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parameter-free tensor operations shared by production and standalone decoders."""

import torch


def rms_norm(x, eps):
    """Normalize the last dimension in float32 and restore the input dtype."""
    values = x.float()
    inverse_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    return (values * inverse_rms).to(x.dtype)


def rotary_cos_sin(position_ids, inv_freq, dtype, scaling=1.0):
    """Build split-half rotary tables from per-pair frequencies and token positions."""
    phase = position_ids.float().unsqueeze(-1) * inv_freq.float()
    angles = torch.cat((phase, phase), dim=-1)
    cos, sin = angles.cos(), angles.sin()
    if not isinstance(scaling, (int, float)) or scaling != 1.0:
        cos, sin = cos * scaling, sin * scaling
    return cos.to(dtype), sin.to(dtype)


def rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def apply_rotary(x, cos, sin):
    """Rotate split-half channels using broadcast-compatible cosine and sine tables."""
    return x * cos + rotate_half(x) * sin


def apply_rotary_prefix(x, cos, sin):
    """Apply split-half rotation to the channels covered by the rotary tables."""
    width = cos.size(-1)
    return torch.cat((apply_rotary(x[..., :width], cos, sin), x[..., width:]), dim=-1)


def select_multimodal_rotary(table, sections):
    """Select temporal, height and width channels for both halves of split-half RoPE."""
    return torch.cat([chunk[i % 3] for i, chunk in enumerate(table.split(tuple(sections) * 2, dim=-1))], dim=-1)


def dbrx_topk(probabilities, top_k, norm_order, uniform=False):
    """Select DBRX expert weights and apply the configured p-norm."""
    weights, indices = probabilities.topk(top_k, dim=-1)
    if norm_order:
        weights = weights / weights.norm(p=norm_order, dim=-1, keepdim=True)
    if uniform:
        indices = (torch.arange(indices.numel(), device=indices.device) % probabilities.shape[-1]).reshape_as(indices)
    return weights, indices
