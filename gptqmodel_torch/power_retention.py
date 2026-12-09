# Copyright 2024 HuggingFace Inc. team.
# Copyright 2025 Manifest AI
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared Torch reference for Brumby degree-2 retention and exponential attention."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .attention import repeat_kv


@dataclass
class PowerRetentionState:
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None
    gates: torch.Tensor | None = None
    valid: torch.Tensor | None = None
    state: torch.Tensor | None = None
    normalizer: torch.Tensor | None = None
    cumulative_length: int = 0
    is_initialized: bool = False


def _feature_map(x, key=False):
    """Symmetric square: <phi_q(q), phi_k(k)> == (q @ k)**2.

    Upper-triangular storage avoids retaining the duplicate off-diagonals.
    The publisher's blocked expansion is an equivalent redundant basis.
    """
    rows, cols = torch.triu_indices(x.shape[-1], x.shape[-1], device=x.device)
    features = x.float()[..., rows] * x.float()[..., cols]
    if key:
        features = features * torch.where(rows == cols, 1.0, 2.0)
    return features


def _compress(layer):
    log_g = layer.gates.cumsum(-1)
    discounted_keys = layer.keys.float() * ((log_g[..., -1:] - log_g) / 2).exp().unsqueeze(-1)
    features = _feature_map(discounted_keys, key=True) * layer.valid[:, None, :, None]
    state = features.transpose(-1, -2) @ layer.values.float()
    normalizer = features.sum(-2)
    if layer.state is not None:
        decay = log_g[..., -1].exp()
        state = state + layer.state * decay[..., None, None]
        normalizer = normalizer + layer.normalizer * decay[..., None]
    layer.state, layer.normalizer = state, normalizer
    layer.keys = layer.values = layer.gates = layer.valid = None


def power_retention(query, key, value, log_gate, valid, layer, chunk_size, scaling):
    """Portable publisher attention formula plus equivalent recurrent prefix.

    All accumulation is FP32 (including recurrent state). Query blocks end at
    cache compression boundaries, so continuation may contain multiple tokens.
    Mutations replace tensors: the model can restore a pre-call cache on error.
    """
    outputs = []
    repeats = query.shape[1] // key.shape[1]
    start = 0
    while start < query.shape[2]:
        pending = 0 if layer.keys is None else layer.keys.shape[2]
        count = query.shape[2] - start if chunk_size is None else min(chunk_size - pending, query.shape[2] - start)
        end = start + count
        q, k, v, g, mask = (
            query[:, :, start:end],
            key[:, :, start:end],
            value[:, :, start:end],
            log_gate[:, :, start:end],
            valid[:, start:end],
        )
        if layer.keys is not None:
            k = torch.cat((layer.keys, k), dim=2)
            v = torch.cat((layer.values, v), dim=2)
            g = torch.cat((layer.gates, g), dim=2)
            mask = torch.cat((layer.valid, mask), dim=1)
        cumulative = g.float().cumsum(-1)
        log_weights = (
            2 * ((q.float() @ repeat_kv(k.float(), repeats).transpose(-1, -2)) * scaling).abs().add(1e-7).log()
        )
        log_weights = log_weights + repeat_kv(cumulative[:, :, -count:, None] - cumulative[:, :, None, :], repeats)
        causal = (
            torch.arange(k.shape[2], device=q.device)[None, :]
            <= (pending + torch.arange(count, device=q.device))[:, None]
        )
        allowed = causal[None, None] & mask[:, None, None, :]
        log_weights = log_weights.masked_fill(~allowed, -torch.inf)
        rowmax = log_weights.amax(-1, keepdim=True)
        rowmax = torch.where(torch.isfinite(rowmax), rowmax, 0.0)
        weights = (log_weights - rowmax).exp()
        numerator = weights @ repeat_kv(v.float(), repeats)
        denominator = weights.sum(-1, keepdim=True) + 1e-6
        if layer.state is not None:
            # Query previous state at the tail's current gated coordinate.
            features = _feature_map(q)
            # Contract each group against its own state without copying a
            # degree-2 summary for every query head.
            grouped = features.unflatten(1, (key.size(1), repeats)).flatten(2, 3)
            state_num = (grouped @ layer.state).unflatten(2, (repeats, count)).flatten(1, 2)
            state_den = (grouped @ layer.normalizer.unsqueeze(-1)).unflatten(2, (repeats, count)).flatten(1, 2)
            log_discount = repeat_kv(cumulative[:, :, -count:], repeats).unsqueeze(-1)
            # Stable merge of unnormalized prefix and normalized local scores.
            log_state_scale = log_discount + 2 * math.log(scaling)
            alpha = torch.maximum(rowmax, log_state_scale)
            local_factor = (rowmax - alpha).exp()
            state_factor = (log_state_scale - alpha).exp()
            numerator = numerator * local_factor + state_num * state_factor
            denominator = denominator * local_factor + state_den * state_factor
        outputs.append((numerator / denominator.clamp_min(torch.finfo(torch.float32).tiny)).to(query.dtype))
        layer.keys, layer.values, layer.gates, layer.valid = k, v, g, mask
        if chunk_size is not None and k.shape[2] >= chunk_size:
            _compress(layer)
        elif chunk_size is not None and end == query.size(2) and not pending:
            # A trailing view after compression must release the full prefill
            # allocation. The padding view can also retain the caller's mask.
            if start:
                layer.keys, layer.values, layer.gates = k.clone(), v.clone(), g.clone()
            layer.valid = mask.clone()
        start = end
    layer.cumulative_length += query.shape[2]
    layer.is_initialized = True
    return torch.cat(outputs, dim=2)



def exponential_retention(query, key, value, allowed, scaling, dropout=0.0):
    repeats = query.size(1) // key.size(1)
    scores = (query.float() @ repeat_kv(key.float(), repeats).transpose(-1, -2)) * scaling
    if allowed is None and query.size(2) > 1:
        allowed = torch.ones_like(scores[0, 0], dtype=torch.bool).tril(key.size(2) - query.size(2))
    if allowed is not None:
        scores = scores.masked_fill(~allowed, -torch.inf)
    weights = F.dropout(scores.softmax(-1).nan_to_num(), dropout)
    return (weights @ repeat_kv(value.float(), repeats)).to(query.dtype)
