# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Llama 4 checkpoint-compatible routing, MLP and complex rotary operations."""

import torch
from torch import nn

from .activations import ACT2FN
from .llama_layers import GatedMLP


class Llama4TextMLP(GatedMLP):
    def __init__(self, config, intermediate_size=None, *, linear=nn.Linear):
        super().__init__(
            config.hidden_size, intermediate_size or config.intermediate_size_mlp, bias=False, linear=linear
        )
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return super().forward(x, self.activation_fn)


class Llama4Router(nn.Linear):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.num_local_experts, bias=False)
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok

    def forward(self, hidden_states):
        logits = super().forward(hidden_states)
        scores, experts = logits.topk(self.top_k, dim=-1)
        selected = torch.full_like(logits, -torch.inf).scatter_(-1, experts, scores)
        return selected.sigmoid(), logits


def _rotate(x, freqs):
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * freqs).flatten(-2).to(x.dtype)


def apply_rotary_emb(xq, xk, freqs_cis):
    rotation = freqs_cis.unsqueeze(-2)
    return _rotate(xq, rotation), _rotate(xk, rotation)
