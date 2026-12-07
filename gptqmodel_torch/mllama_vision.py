# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared Mllama vision tile positioning and patch extraction."""

from types import SimpleNamespace

import torch
from torch import nn

from .attention import eager_gqa
from .llava import _VisionMLP


class MllamaPrecomputedAspectRatioEmbedding(nn.Module):
    def __init__(self, config, is_gated=True):
        super().__init__()
        self.tiles = config.max_num_tiles
        self.embedding = nn.Embedding(config.max_aspect_ratio_id + 1, self.tiles * config.hidden_size)
        self.gate = nn.Parameter(torch.zeros(1)) if is_gated else None

    def forward(self, hidden_states, aspect_ratio_ids):
        y = self.embedding(aspect_ratio_ids).reshape(-1, self.tiles, 1, hidden_states.shape[-1])
        if self.gate is not None:
            y = y * self.gate.tanh()
        return hidden_states + y


class MllamaPrecomputedPositionEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tiles = config.max_num_tiles
        self.tokens = (config.image_size // config.patch_size) ** 2 + 1
        self.gate = nn.Parameter(torch.zeros(1))
        self.embedding = nn.Parameter(torch.randn(self.tokens, config.hidden_size))
        self.tile_embedding = nn.Embedding(
            config.max_aspect_ratio_id + 1, self.tiles * self.tokens * config.hidden_size
        )

    def forward(self, hidden_states, aspect_ratio_ids):
        gate = self.gate.tanh()
        tile = self.tile_embedding(aspect_ratio_ids).reshape(-1, self.tiles, self.tokens, hidden_states.shape[-1])
        return hidden_states + self.embedding * (1 - gate) + tile * gate


def init_vision(self, config, encoder):
    d = config.hidden_size
    self.class_embedding = nn.Parameter(torch.randn(d))
    self.patch_embedding = nn.Conv2d(config.num_channels, d, config.patch_size, stride=config.patch_size, bias=False)
    self.gated_positional_embedding = MllamaPrecomputedPositionEmbedding(config)
    self.pre_tile_positional_embedding = MllamaPrecomputedAspectRatioEmbedding(config)
    self.post_tile_positional_embedding = MllamaPrecomputedAspectRatioEmbedding(config)
    self.layernorm_pre = nn.LayerNorm(d, eps=config.norm_eps)
    self.layernorm_post = nn.LayerNorm(d, eps=config.norm_eps)
    self.transformer = encoder(config, config.num_hidden_layers)
    self.global_transformer = encoder(config, config.num_global_layers, True)


def prepend_class_token(cls, hidden):
    return torch.cat((cls.expand(hidden.size(0), 1, -1), hidden), 1)


def encode_tiles(self, pixel_values, aspect_ratio_ids, aspect_ratio_mask):
    b, n, t = pixel_values.shape[:3]
    patches = (
        self.patch_embedding(pixel_values.flatten(0, 2).to(self.patch_embedding.weight.dtype))
        .flatten(2)
        .transpose(1, 2)
    )
    ids = aspect_ratio_ids.reshape(-1, 1)
    patches = self.pre_tile_positional_embedding(patches.unflatten(0, (b * n, t)), ids)
    patches = prepend_class_token(self.class_embedding, patches.flatten(0, 1)).unflatten(0, (b * n, t))
    patches = self.layernorm_pre(self.gated_positional_embedding(patches, ids))
    seq = patches.size(2)
    pad = (-seq) % 8
    padded = nn.functional.pad(patches, (0, 0, 0, pad))
    valid = aspect_ratio_mask.reshape(b * n, t, 1).bool().expand(-1, -1, seq)
    blocked = ~nn.functional.pad(valid, (0, pad)).flatten(1)
    mask = (blocked[:, None, :, None] & blocked[:, None, None, :]).to(patches.dtype) * torch.finfo(patches.dtype).min
    local = self.transformer(padded.flatten(1, 2), mask)
    normalized = self.layernorm_post(local.last_hidden_state).reshape_as(padded)
    positioned = self.post_tile_positional_embedding(normalized, ids)
    global_out = self.global_transformer(positioned.flatten(1, 2), mask)

    def restored(x):
        return x.reshape(b, n, t, seq + pad, -1)[:, :, :, :seq]

    extra = [restored(local.hidden_states[i]) for i in self.config.intermediate_layers_indices]
    features = restored(global_out.last_hidden_state)
    if extra:
        features = torch.cat((features, torch.stack(extra, dim=-1).flatten(-2)), dim=-1)
    return features


class MllamaVisionAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.head_dim = d // config.num_attention_heads
        self.num_key_value_groups = 1
        self.is_causal = False
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        def heads(linear):
            return linear(hidden_states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        y, w = self.attend(heads(self.q_proj), heads(self.k_proj), heads(self.v_proj), attention_mask, **kwargs)
        return self.o_proj(y.flatten(2)), w

    def attend(self, q, k, v, mask, **kwargs):
        return eager_gqa(q, k, v, mask, self.head_dim**-0.5, 1, 0, self.training)


class MllamaVisionEncoderLayer(nn.Module):
    attention_class = MllamaVisionAttention

    def __init__(self, config, is_gated=False):
        super().__init__()
        self.self_attn = self.attention_class(config)
        self.mlp = self.make_mlp(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.gate_attn = nn.Parameter(torch.zeros(1)) if is_gated else None
        self.gate_ffn = nn.Parameter(torch.zeros(1)) if is_gated else None

    def make_mlp(self, config):
        return _VisionMLP(vars(config))

    def forward(self, hidden_states, attention_mask=None):
        y, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask)
        if self.gate_attn is not None:
            y = self.gate_attn.tanh() * y
        x = hidden_states + y
        y = self.mlp(self.post_attention_layernorm(x))
        if self.gate_ffn is not None:
            y = self.gate_ffn.tanh() * y
        return x + y


class MllamaVisionEncoder(nn.Module):
    layer_class = MllamaVisionEncoderLayer
    output_class = SimpleNamespace

    def __init__(self, config, num_layers=32, is_gated=False):
        super().__init__()
        self.layers = nn.ModuleList(self.layer_class(config, is_gated) for _ in range(num_layers))

    def forward(self, hidden_states, attention_mask=None):
        # The vision projector selects the outputs of individual local encoder blocks.
        features = []
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
            features.append(hidden_states)
        return self.output_class(last_hidden_state=hidden_states, hidden_states=tuple(features))
