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
