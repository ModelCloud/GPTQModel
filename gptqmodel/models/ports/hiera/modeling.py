# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import nn

from ..model_entry import TypedModelBase
from ..runtime import ImageClassifierOutput, can_return_tuple
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import HieraConfig


class HieraEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_embedding = nn.Conv2d(
            config.channels, config.embed_dim, config.patch_size, stride=config.patch_stride, padding=config.patch_padding
        )
        self.position_embedding = nn.Parameter(torch.empty(1, math.prod(config.grid_size), config.embed_dim))

    def forward(self, pixels):
        grid = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))
        batch, width, height, length = grid.shape
        tokens = grid.flatten(2).transpose(1, 2) + self.position_embedding
        # Put the three pairs of intra-unit row/column bits in pooling order.
        # The innermost token index then enumerates independent mask units.
        tiles = tokens.reshape(batch, height // 8, 2, 2, 2, length // 8, 2, 2, 2, width)
        return tiles.permute(0, 4, 8, 3, 7, 2, 6, 1, 5, 9).reshape_as(tokens)


class HieraAttention(nn.Module):
    def __init__(self, source, width, heads, windows, pool):
        super().__init__()
        self.heads = heads
        self.windows = windows
        self.pool = pool
        self.head_dim = width // heads
        self.fused_qkv = nn.Linear(source, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, states):
        batch, count, _ = states.shape
        qkv = self.fused_qkv(states).reshape(batch, count // self.windows, self.windows, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(3, 0, 4, 2, 1, 5).unbind(0)
        if self.pool:
            query = query.unflatten(-2, (4, -1)).amax(dim=-3)
        scores = (query * self.head_dim ** -0.5) @ key.transpose(-2, -1)
        weights = scores.softmax(dim=-1)
        context = (weights @ value).permute(0, 3, 2, 1, 4).reshape(batch, -1, self.heads * self.head_dim)
        return self.out(context), weights


class HieraMLP(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.up = nn.Linear(width, intermediate)
        self.down = nn.Linear(intermediate, width)

    def forward(self, states):
        return self.down(nn.functional.gelu(self.up(states)))


class HieraBlock(nn.Module):
    def __init__(self, config, stage, pool):
        super().__init__()
        width = config.embed_dim << stage
        source = width // 2 if pool else width
        # Transition blocks still attend over the preceding stage's keys.
        local = config.masked_unit_attention[stage - int(pool)]
        windows = math.prod(config.grid_size) // 64 if local else 1
        self.input_layernorm = nn.LayerNorm(source, eps=config.layer_norm_eps)
        self.residual_projection = nn.Linear(source, width) if pool else None
        self.self_attn = HieraAttention(source, width, config.heads[stage], windows, pool)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = HieraMLP(width, int(width * config.mlp_ratio))

    def forward(self, states, output_attentions=False, **kwargs):
        normalized = self.input_layernorm(states)
        if self.residual_projection is not None:
            states = self.residual_projection(normalized).unflatten(1, (4, -1)).amax(dim=1)
        attention, weights = self.self_attn(normalized)
        states = states + attention
        states = states + self.mlp(self.post_attention_layernorm(states))
        return (states, weights) if output_attentions else states


class HieraEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList()
        self.stage_ends = set()
        for stage, depth in enumerate(config.depths):
            for index in range(depth):
                self.layers.append(HieraBlock(config, stage, stage > 0 and index == 0))
            self.stage_ends.add(len(self.layers))

    def forward(self, states, output_hidden_states, output_attentions):
        hidden = [states] if output_hidden_states else []
        attentions = []
        for index, layer in enumerate(self.layers, 1):
            if output_attentions and index in self.stage_ends:
                states, weights = layer(states, output_attentions=True)
                attentions.append(weights)
            else:
                states = layer(states)
            if output_hidden_states and index in self.stage_ends:
                hidden.append(states)
        return states, tuple(hidden) or None, tuple(attentions) or None


class HieraForImageClassification(TypedModelBase):
    config_class = HieraConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = HieraEmbeddings(config)
        self.encoder = HieraEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, HieraEmbeddings):
            init.trunc_normal_(module.position_embedding, std=self.config.initializer_range)

    def get_input_embeddings(self):
        return self.embeddings.patch_embedding

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, output_attentions=False, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("Hiera supports classifier inference only")
        if pixel_values.shape[1:] != (self.config.channels, *self.config.image_size):
            raise ValueError("Hiera requires batched channel-first pixels at the configured image size")
        states, hidden, attentions = self.encoder(self.embeddings(pixel_values), output_hidden_states, output_attentions)
        pooled = self.final_layernorm(states.mean(dim=1))
        return ImageClassifierOutput(logits=self.classifier(pooled), hidden_states=hidden, attentions=attentions)
