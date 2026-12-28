# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from .nn import stable_expert_indices


def load_balancing_loss_func(gate_logits, num_experts=None, top_k=2, attention_mask=None, *, stable=False):
    if not isinstance(gate_logits, tuple) or not gate_logits:
        return 0
    device = gate_logits[0].device
    counts = torch.zeros(num_experts, device=device, dtype=torch.float32)
    mass = torch.zeros_like(counts)
    tokens = 0
    if attention_mask is not None:
        if attention_mask.ndim == 2:
            # Cached keys precede the current queries in each batch row.
            query_length = gate_logits[0].size(0) // attention_mask.size(0)
            attention_mask = attention_mask[:, -query_length:]
        mask = attention_mask.reshape(-1).to(device=device, dtype=torch.float32)

    for layer in gate_logits:
        if stable:
            probabilities = layer.softmax(-1, dtype=torch.float32)
            selected = stable_expert_indices(probabilities, top_k)
        else:
            probabilities = layer.softmax(-1)
            selected = probabilities.topk(top_k, dim=-1).indices
        if attention_mask is None:
            weights = probabilities.new_ones((), dtype=torch.float32)
            tokens += layer.size(0)
        else:
            weights = mask.to(layer.device)[:, None]
            probabilities = probabilities.float() * weights
        # Sum over routing slots directly, avoiding a [tokens, k, experts] one-hot tensor.
        local = counts.new_zeros(num_experts, device=layer.device)
        local.scatter_add_(0, selected.flatten(), weights.expand_as(selected).reshape(-1))
        counts += local.to(device)
        mass = mass + probabilities.sum(0, dtype=torch.float32).to(device)

    if attention_mask is not None:
        tokens = (mask.sum() * len(gate_logits)).clamp_min(1)
    return (counts / tokens * (mass / tokens)).sum() * num_experts


masked_load_balancing_loss = load_balancing_loss_func
