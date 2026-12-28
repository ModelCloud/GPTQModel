# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Learned visual latents with cross-attention to patches and other latents."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import split_heads


class IdeficsPerceiverAttention(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.head_dim = config.head_dim
        projected = config.attention_heads * self.head_dim
        self.context_layernorm = nn.LayerNorm(width)
        self.latents_layernorm = nn.LayerNorm(width)
        self.q = nn.Linear(width, projected, bias=False)
        self.k = nn.Linear(width, projected, bias=False)
        self.v = nn.Linear(width, projected, bias=False)
        self.out = nn.Linear(projected, width, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim) if config.qk_layer_norms_perceiver else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if config.qk_layer_norms_perceiver else nn.Identity()

    def forward(self, latents, context):
        queries = self.latents_layernorm(latents)
        memory = torch.cat((self.context_layernorm(context), queries), dim=1)
        q = self.q_norm(split_heads(self.q(queries), self.head_dim).transpose(1, 2))
        k = self.k_norm(split_heads(self.k(memory), self.head_dim).transpose(1, 2))
        v = split_heads(self.v(memory), self.head_dim).transpose(1, 2)
        scores = (q * self.head_dim ** -0.5) @ k.transpose(-2, -1)
        probabilities = (scores - scores.amax(dim=-1, keepdim=True).detach()).softmax(dim=-1)
        return self.out((probabilities @ v).transpose(1, 2).flatten(-2))


class IdeficsPerceiverMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(4 * width, width, bias=False)

    def forward(self, latents):
        return self.down(F.relu(self.up(latents)))


class IdeficsPerceiverLayer(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.cross_attn = IdeficsPerceiverAttention(config, width)
        self.post_attention_layernorm = nn.LayerNorm(width)
        self.mlp = IdeficsPerceiverMLP(width)

    def forward(self, latents, context):
        latents = latents + self.cross_attn(latents, context)
        return latents + self.mlp(self.post_attention_layernorm(latents))


class IdeficsPerceiverResampler(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.latents = nn.Parameter(torch.empty(config.latents, width))
        self.layers = nn.ModuleList(IdeficsPerceiverLayer(config, width) for _ in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(width)

    def forward(self, context):
        latents = self.latents.expand(context.size(0), -1, -1)
        for layer in self.layers:
            latents = layer(latents, context)
        return self.final_layernorm(latents)
