# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tensor operations shared by native and packed DeepSeek decoders."""

import torch

from .nn import stable_expert_indices


def expand_mla_key_value(projected, position_key, heads, key_width, value_width):
    batch, _, length, _ = position_key.shape
    expanded = projected.reshape(batch, length, heads, -1).transpose(1, 2)
    key, value = expanded.split((key_width, value_width), dim=-1)
    return torch.cat((key, position_key.expand(-1, heads, -1, -1)), dim=-1), value


def rotate_complex_pairs(x, frequencies):
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * frequencies).flatten(-2).to(x.dtype)


def _expert_indices(scores, count, stable):
    if stable:
        return stable_expert_indices(scores, count)
    return scores.topk(count, dim=-1, sorted=False).indices


def grouped_expert_indices(scores, groups, keep, top_k, *, stable=False, inactive_score=-torch.inf):
    if keep == groups:
        return _expert_indices(scores, top_k, stable)
    grouped = scores.reshape(-1, groups, scores.size(-1) // groups)
    ranking = grouped.topk(min(2, grouped.size(-1)), dim=-1).values.sum(-1)
    retained = _expert_indices(ranking, keep, stable)
    active = torch.zeros_like(ranking, dtype=torch.bool).scatter_(1, retained, True)
    candidates = grouped.masked_fill(~active.unsqueeze(-1), inactive_score).reshape_as(scores)
    return _expert_indices(candidates, top_k, stable)


def deepseek_v3_topk(
    logits, correction_bias, groups, keep, top_k, normalize, scale, *, stable=False, inactive_score=-torch.inf,
    corrected_weights=False,
):
    probabilities = logits.sigmoid()
    corrected = probabilities + correction_bias
    indices = grouped_expert_indices(corrected, groups, keep, top_k, stable=stable, inactive_score=inactive_score)
    weights = (corrected if corrected_weights else probabilities).gather(-1, indices)
    if normalize:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return weights * scale, indices


def mimo_v2_topk(logits, correction_bias, groups, keep, top_k, normalize, scale):
    return deepseek_v3_topk(
        logits, correction_bias, groups, keep, top_k, top_k > 1 and normalize, scale,
        stable=True, inactive_score=-torch.inf,
    )


def deepseek_v2_topk(logits, method, groups, keep, top_k, normalize, scale):
    scores = logits.softmax(-1)
    if method == "group_limited_greedy":
        grouped = scores.reshape(-1, groups, scores.size(-1) // groups)
        ranking = grouped.amax(-1)
        retained = ranking.topk(keep, sorted=False).indices
        active = torch.zeros_like(ranking, dtype=torch.bool).scatter_(1, retained, True)
        scores = grouped.masked_fill(~active.unsqueeze(-1), 0).reshape_as(scores)
    weights, indices = scores.topk(top_k, sorted=False)
    if normalize and top_k > 1:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return weights * scale, indices


def scaled_index_scores(dot, weights, head_dim):
    scores = (dot * head_dim**-0.5).relu().transpose(1, 2)
    weights = (weights.float() * weights.size(-1)**-0.5).unsqueeze(-2)
    return (weights @ scores).squeeze(-2)
