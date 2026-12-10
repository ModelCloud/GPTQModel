# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tensor operations shared by the fused and converted DBRX checkpoints."""

import torch

from gptqmodel_torch.attention import expand_grouped_kv as repeat_kv
from gptqmodel_torch.attention import expanded_eager_attention as eager_attention_forward
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half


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


__all__ = ["apply_rotary_pos_emb", "eager_attention_forward", "load_balancing_loss_func", "repeat_kv", "rotate_half"]
