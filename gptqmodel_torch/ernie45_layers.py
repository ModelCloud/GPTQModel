# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared ERNIE text rotary and expert routing operations."""

import torch
from torch import nn
from torch.nn import functional as F

from .nn import rotate_pairs


def ernie_rotary_qk(query, key, cos, sin):
    width = cos.size(-1) // 2
    cos, sin = cos[..., :width], sin[..., :width]
    return rotate_pairs(query, sin, cos), rotate_pairs(key, sin, cos)


class Ernie4_5_MoeStatics(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.e_score_correction_bias = nn.Parameter(torch.zeros(1, config.moe_num_experts), requires_grad=False)

    def forward(self, scores):
        return scores + self.e_score_correction_bias


class Ernie4_5_MoeTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.moe_k
        self.num_experts = config.moe_num_experts
        self.norm_min = config.moe_norm_min
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.hidden_size))
        self.moe_statics = Ernie4_5_MoeStatics(config)

    def forward(self, hidden_states):
        device_type = hidden_states.device.type if isinstance(hidden_states.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            logits = F.linear(hidden_states.float(), self.weight.float())
            scores = logits.softmax(dim=-1, dtype=torch.float32)
            # The correction affects expert selection. Mixture weights use the original probabilities.
            indices = self.moe_statics(scores).topk(self.top_k, dim=-1).indices
            weights = scores.gather(-1, indices)
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(self.norm_min)
        return logits, weights.to(hidden_states.dtype), indices
