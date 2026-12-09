# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F


def rotate_every_two(x):
    return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)


def create_sinusoidal_positions(num_pos, dim):
    rates = 1 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
    phase = torch.outer(torch.arange(num_pos).float(), rates)
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


def apply_rotary_pos_emb(tensor, sin, cos):
    sine = sin.repeat_interleave(2, dim=-1).unsqueeze(2)
    cosine = cos.repeat_interleave(2, dim=-1).unsqueeze(2)
    return tensor * cosine + rotate_every_two(tensor) * sine


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    scores = (query.float() @ key.float().transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = F.dropout(scores.softmax(dim=-1).to(value.dtype), dropout, module.training)
    return (weights @ value).transpose(1, 2).contiguous(), weights
