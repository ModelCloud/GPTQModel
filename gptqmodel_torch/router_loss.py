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
