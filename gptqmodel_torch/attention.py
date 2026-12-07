# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PyTorch tensor operations for grouped-query attention."""

import torch
from torch.nn import functional as F


def split_heads(projected, head_dim):
    """Split the final projection dimension into heads and channels."""
    return projected.unflatten(-1, (-1, head_dim))


def repeat_kv(hidden_states, n_rep):
    if n_rep == 1:
        return hidden_states
    return hidden_states.repeat_interleave(n_rep, dim=1)


def eager_gqa(query, key, value, attention_mask, scaling, groups, dropout, training):
    """Return sequence-major context and the post-dropout attention weights."""
    keys = repeat_kv(key, groups)
    scores = (query @ keys.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=training)
    result = weights @ repeat_kv(value, groups)
    return result.transpose(1, 2).contiguous(), weights
