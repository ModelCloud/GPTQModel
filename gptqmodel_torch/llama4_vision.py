# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Llama 4 vision layers shared by packed and native checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import eager_gqa
from .llama4_layers import _rotate
from .vision_patches import merge_square_patches


class Llama4VisionMLP2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dropout = config.projector_dropout
        expanded = int(config.hidden_size / config.pixel_shuffle_ratio**2)
        self.fc1 = nn.Linear(expanded, config.projector_input_dim, bias=False)
        self.fc2 = nn.Linear(config.projector_input_dim, config.projector_output_dim, bias=False)
        self.activation_fn = nn.GELU()

    def forward(self, hidden_states):
        for layer in (self.fc1, self.fc2):
            hidden_states = self.activation_fn(layer(hidden_states))
            hidden_states = F.dropout(hidden_states, self.dropout, self.training)
        return hidden_states


class Llama4MultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_1 = nn.Linear(
            config.vision_config.vision_output_dim,
            config.text_config.hidden_size,
            bias=config.vision_config.multi_modal_projector_bias,
        )

    def forward(self, image_features):
        return self.linear_1(image_features)


def pixel_shuffle(input_tensor, shuffle_ratio):
    return merge_square_patches(input_tensor, int(1 / shuffle_ratio))


class Llama4VisionPixelShuffleMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pixel_shuffle_ratio = config.pixel_shuffle_ratio
        self.mlp = Llama4VisionMLP2(config)

    def forward(self, encoded_patches):
        return self.mlp(pixel_shuffle(encoded_patches, self.pixel_shuffle_ratio))


def reshape_for_broadcast(freqs_ci, query):
    return freqs_ci.unsqueeze(0)


def vision_apply_rotary_emb(query, key, freqs_ci):
    freqs = reshape_for_broadcast(freqs_ci, query)
    return _rotate(query, freqs), _rotate(key, freqs)


class Llama4VisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.num_key_value_groups = 1
        self.attention_dropout = config.attention_dropout
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.o_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self, hidden_states, freqs_ci, attention_mask=None, cache=None, **kwargs):
        b, s, _ = hidden_states.shape
        q, k, v = (
            p(hidden_states).view(b, s, self.num_heads, self.head_dim) for p in (self.q_proj, self.k_proj, self.v_proj)
        )
        q, k = vision_apply_rotary_emb(q, k, freqs_ci)
        result, weights = self.attend(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attention_mask, **kwargs
        )
        return self.o_proj(result.reshape_as(hidden_states)), weights

    def attend(self, q, k, v, mask, **kwargs):
        return eager_gqa(q, k, v, mask, self.scaling, 1, self.attention_dropout, self.training)


class Llama4VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation_fn = nn.GELU()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states):
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class Llama4VisionEncoderLayer(nn.Module):
    attention_class = Llama4VisionAttention

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = self.attention_class(config)
        self.mlp = Llama4VisionMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)

    def forward(self, hidden_state, freqs_ci, attention_mask=None, output_attentions=None):
        update, attn = self.self_attn(self.input_layernorm(hidden_state), freqs_ci, attention_mask)
        hidden = hidden_state + update
        result = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return (result, attn) if output_attentions else (result,)


class Llama4UnfoldConvolution(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.unfold = nn.Unfold(config.patch_size, stride=config.patch_size)
        self.linear = nn.Linear(config.num_channels * config.patch_size**2, config.hidden_size, bias=False)

    def forward(self, hidden_states):
        return self.linear(self.unfold(hidden_states).transpose(1, 2))


class Llama4VisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer("freqs_ci", self._compute_freqs_ci(config), persistent=False)

    @staticmethod
    def _compute_freqs_ci(config):
        width = config.hidden_size // config.num_attention_heads
        side = config.image_size // config.patch_size
        exponent = torch.arange(0, width, 4, dtype=torch.float32) / width
        inv = (config.rope_parameters["rope_theta"] ** exponent).reciprocal()
        ids = torch.arange(side**2)
        x = (ids % side + 1)[:, None] * inv
        y = (ids // side + 1)[:, None] * inv
        angles = F.pad(torch.cat((x, y), dim=-1), (0, 0, 0, 1))
        return torch.complex(angles.cos(), angles.sin()).unsqueeze(1)

    def forward(self, hidden_states):
        return self.freqs_ci.to(hidden_states.device)
