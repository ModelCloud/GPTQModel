# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared query gating and local masks for IQuest Loop Coder."""

from functools import wraps

import torch
from torch import nn


def guard_iquest_cache(cache_type):
    """Restore caller-owned loop state if a decoder, head or loss fails."""
    def decorate(forward):
        @wraps(forward)
        def guarded(self, *args, **kwargs):
            # Both public runtimes accept cache as the fourth argument.
            cache = kwargs.get("cache", args[3] if len(args) > 3 else None)
            if not isinstance(cache, cache_type):
                return forward(self, *args, **kwargs)
            state = cache.snapshot()
            try:
                return forward(self, *args, **kwargs)
            except BaseException:
                cache.restore(state)
                raise
        return guarded
    return decorate


class QueryGate(nn.Module):
    """Per-head scalar gate over the RoPE-transformed query."""

    def __init__(self, heads, head_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(heads, head_dim))
        self.bias = nn.Parameter(torch.zeros(heads))

    def forward(self, query):
        logits = (query * self.weight[None, :, None, :]).sum(dim=-1) + self.bias[None, :, None]
        return torch.sigmoid(logits).unsqueeze(-1)


def iquest_eager_attention_mask(attention_mask):
    """Use the finite eager masking sentinel for fully masked padding rows."""
    if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4 and attention_mask.is_floating_point():
        return attention_mask.clamp_min(torch.finfo(attention_mask.dtype).min)
    return attention_mask


def iquest_local_attention_mask(attention_mask, *, query_offset, key_offset, length, window, device, eager=True):
    """Align a full attention mask with local keys and enforce the causal window."""
    queries = torch.arange(length, device=device) + query_offset
    end = query_offset + length
    keys = torch.arange(key_offset, end, device=device)
    distance = queries[:, None] - keys[None, :]
    allowed = ((distance >= 0) & (distance < window))[None, None]
    if attention_mask is None:
        return allowed
    mask = attention_mask[..., key_offset:end]
    if mask.dtype == torch.bool:
        return mask & allowed
    fill = torch.finfo(mask.dtype).min if eager else float("-inf")
    return mask.masked_fill(~allowed, fill)
