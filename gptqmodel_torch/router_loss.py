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
        mask = attention_mask.reshape(-1).repeat(logits.shape[0] // attention_mask.numel()).to(device=logits.device, dtype=torch.float32)
        frequency = (assignments * mask[:, None, None]).sum(0) / mask.sum()
        importance = (probabilities * mask[:, None]).sum(0) / mask.sum()
    return (frequency * importance).sum() * num_experts


def masked_load_balancing_loss(gate_logits, num_experts=None, top_k=2, attention_mask=None):
    """Compute Switch routing loss while retaining the mask's reduction dtype."""
    if not isinstance(gate_logits, tuple):
        return 0
    compute_device = gate_logits[0].device
    concatenated_gate_logits = torch.cat([layer.to(compute_device) for layer in gate_logits])
    routing_weights = torch.nn.functional.softmax(concatenated_gate_logits, dim=-1)

    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)

    expert_mask = torch.nn.functional.one_hot(selected_experts, num_experts)

    if attention_mask is None:
        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.mean(expert_mask.float(), dim=0)

        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.mean(routing_weights, dim=0)
    else:
        batch_size, sequence_length = attention_mask.shape
        num_hidden_layers = concatenated_gate_logits.shape[0] // (batch_size * sequence_length)

        # Compute the mask that masks all padding tokens as 0 with the same shape of expert_mask
        expert_attention_mask = (
            attention_mask[None, :, :, None, None]
            .expand((num_hidden_layers, batch_size, sequence_length, top_k, num_experts))
            .reshape(-1, top_k, num_experts)
            .to(compute_device)
        )

        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.sum(expert_mask.float() * expert_attention_mask, dim=0) / torch.sum(
            expert_attention_mask, dim=0
        )

        # Compute the mask that masks all padding tokens as 0 with the same shape of tokens_per_expert
        router_per_expert_attention_mask = (
            attention_mask[None, :, :, None]
            .expand((num_hidden_layers, batch_size, sequence_length, num_experts))
            .reshape(-1, num_experts)
            .to(compute_device)
        )

        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.sum(routing_weights * router_per_expert_attention_mask, dim=0) / torch.sum(
            router_per_expert_attention_mask, dim=0
        )

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts
