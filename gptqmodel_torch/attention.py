# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PyTorch tensor operations for grouped-query attention."""

import torch
from torch.nn import functional as F


def split_heads(projected, head_dim):
    """Split the final projection dimension into heads and channels."""
    return projected.unflatten(-1, (-1, head_dim))


def split_gated_query(projected, head_dim):
    """Separate the query and output gate stored side by side in each head."""
    return split_heads(projected, 2 * head_dim).chunk(2, dim=-1)


def repeat_kv(hidden_states, n_rep):
    if n_rep == 1:
        return hidden_states
    return hidden_states.repeat_interleave(n_rep, dim=1)


def doge_attention_bias(value, mask, queries, groups, decay, project_decay, keep):
    """Rank visible keys by Doge's value-dependent bias, breaking ties by position."""
    keys = value.size(-2)
    projected = project_decay(value.transpose(1, 2).flatten(2))
    bias = (F.softplus(projected) * decay).exp().transpose(1, 2).unsqueeze(-2)
    if mask is None:
        allowed = torch.ones(queries, keys, device=value.device, dtype=torch.bool).tril(keys - queries)
    elif mask.dtype == torch.bool:
        allowed = mask
    else:
        allowed = mask == 0
    if allowed.ndim == 4 and allowed.size(1) == bias.size(1) * groups:
        bias = repeat_kv(bias, groups)
    minimum = torch.finfo(value.dtype).min
    bias = bias.expand(-1, -1, queries, -1).masked_fill(~allowed, minimum)
    if keys > keep:
        # Unstable top-k can pick different valid keys after padding to the batch width.
        order = bias.argsort(dim=-1, descending=True, stable=True)[..., :keep]
        selected = torch.zeros_like(bias, dtype=torch.bool).scatter_(-1, order, True)
        bias = bias.masked_fill(~selected, minimum)
    return repeat_kv(bias, value.size(1) * groups // bias.size(1))


def eager_gqa(
    query, key, value, attention_mask, scaling, groups, dropout, training, *,
    sinks=None, causal=False, normalize_sink_weights=False,
):
    """Return sequence-major context and the post-dropout attention weights."""
    keys = repeat_kv(key, groups)
    scores = (query @ keys.transpose(-1, -2)) * scaling
    queries, columns = scores.shape[-2:]
    if causal and attention_mask is None and queries > 1:
        attention_mask = torch.ones(queries, columns, dtype=torch.bool, device=query.device).tril_(columns - queries)
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + attention_mask
    if normalize_sink_weights:
        sink_scores = sinks.view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
        scores = torch.cat((scores, sink_scores), dim=-1)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    if normalize_sink_weights:
        weights = weights[..., :-1]
    weights = F.dropout(weights, p=dropout, training=training)
    result = weights @ repeat_kv(value, groups)
    if sinks is not None and not normalize_sink_weights:
        # A learned sink contributes to the denominator with a zero value vector.
        evidence = scores.float().logsumexp(dim=-1, keepdim=True)
        share = (evidence - sinks.view(1, -1, 1, 1)).sigmoid().to(result.dtype)
        result = torch.where(evidence.isneginf(), 0, result * share)
    return result.transpose(1, 2).contiguous(), weights
