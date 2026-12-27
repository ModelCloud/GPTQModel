# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn


def load_balancing_loss_func(gate_logits, num_experts=None, top_k=2, attention_mask=None):
    if not isinstance(gate_logits, tuple) or not gate_logits:
        return 0
    logits = torch.cat([part.to(gate_logits[0].device) for part in gate_logits])
    probabilities = logits.softmax(dim=-1)
    assignments = nn.functional.one_hot(probabilities.topk(top_k, dim=-1).indices, num_classes=num_experts).float()
    if attention_mask is None:
        frequency = assignments.mean(dim=0)
        importance = probabilities.mean(dim=0)
    else:
        if attention_mask.ndim == 2:
            # The cache adds prefix keys, while each router reports current query tokens.
            query_length = gate_logits[0].size(0) // attention_mask.size(0)
            attention_mask = attention_mask[:, -query_length:]
        mask = attention_mask.reshape(-1).repeat(logits.size(0) // attention_mask.numel())
        mask = mask.to(device=logits.device, dtype=torch.float32)
        valid_tokens = mask.sum().clamp_min(1)
        frequency = (assignments * mask[:, None, None]).sum(0) / valid_tokens
        importance = (probabilities * mask[:, None]).sum(0) / valid_tokens
    return (frequency * importance).sum() * num_experts


def masked_load_balancing_loss(gate_logits, num_experts=None, top_k=2, attention_mask=None):
    """Compute Switch routing loss while retaining the mask's reduction dtype."""
    if not isinstance(gate_logits, tuple):
        return 0
    device = gate_logits[0].device
    logits = torch.cat([layer.to(device) for layer in gate_logits])
    probabilities = logits.softmax(-1)
    assignments = nn.functional.one_hot(probabilities.topk(top_k, dim=-1).indices, num_experts).float()
    if attention_mask is None:
        frequency = assignments.mean(0)
        importance = probabilities.mean(0)
    else:
        mask = attention_mask.to(device).reshape(-1).repeat(logits.size(0) // attention_mask.numel())
        assignment_mask = mask[:, None, None].expand_as(assignments)
        probability_mask = mask[:, None].expand_as(probabilities)
        frequency = (assignments * assignment_mask).sum(0) / assignment_mask.sum(0)
        importance = (probabilities * probability_mask).sum(0) / probability_mask.sum(0)
    return (frequency * importance).sum() * num_experts
