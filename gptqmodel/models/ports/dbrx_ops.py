# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tensor operations shared by the fused and converted DBRX checkpoints."""

import torch
from torch.nn import functional as F


def rotate_half(x):
    real, imaginary = x.chunk(2, dim=-1)
    return torch.cat((-imaginary, real), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cosine = cos.unsqueeze(unsqueeze_dim)
    sine = sin.unsqueeze(unsqueeze_dim)
    return q * cosine + rotate_half(q) * sine, k * cosine + rotate_half(k) * sine


def repeat_kv(hidden_states, n_rep):
    if n_rep == 1:
        return hidden_states
    groups = hidden_states.unsqueeze(2).expand(-1, -1, n_rep, -1, -1)
    return groups.flatten(1, 2)


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    keys = repeat_kv(key, module.num_key_value_groups)
    scores = (query @ keys.transpose(-2, -1)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, dropout, training=module.training)
    context = weights @ repeat_kv(value, module.num_key_value_groups)
    return context.transpose(1, 2).contiguous(), weights


def load_balancing_loss_func(gate_logits, num_experts=None, top_k=2, attention_mask=None):
    """Weight each expert's mean routing probability by its token assignment frequency."""
    if not isinstance(gate_logits, tuple):
        return 0
    device = gate_logits[0].device
    counts = torch.zeros(num_experts, device=device, dtype=torch.float32)
    mass = torch.zeros_like(counts)
    valid = None if attention_mask is None else attention_mask.to(device, torch.float32).reshape(-1, 1)
    tokens = 0
    for layer in gate_logits:
        probabilities = layer.to(device).softmax(dim=-1)
        choices = probabilities.topk(top_k, dim=-1).indices
        weight = counts.new_ones(()) if valid is None else valid
        counts.scatter_add_(0, choices.flatten(), weight.expand_as(choices).reshape(-1))
        mass = mass + (probabilities.float() * weight).sum(dim=0)
        tokens += layer.shape[0]

    denominator = tokens if valid is None else valid.sum() * len(gate_logits)
    return (counts / denominator * (mass / denominator)).sum() * num_experts
