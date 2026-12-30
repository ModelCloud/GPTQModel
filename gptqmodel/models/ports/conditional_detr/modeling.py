# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Separate content and spatial evidence in each decoder attention head."""

import math

import torch
from torch import nn

from gptqmodel_torch.attention import encoder_eager_attn

from ..d_fine.decoder import RegressionHead
from ..d_fine.encoder import DFineFeedForward
from ..detr.modeling import DetrForObjectDetection, DetrModel, DetrOutput
from ..runtime import ALL_ATTN_FUNCTIONS
from .configuration import ConditionalDetrConfig


class ConditionalDetrAttn(nn.Module):
    eager_attn_forward = staticmethod(encoder_eager_attn)

    def __init__(self, config, *, cross=False, first=False):
        super().__init__()
        self.config = config
        self.attn_heads = config.decoder_attention_heads
        width = config.hidden_size
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.attention_dropout = config.attention_dropout
        self.key_position = nn.Linear(width, width)
        self.query_position = nn.Linear(width, width) if first or not cross else None
        self.query_sine = nn.Linear(width, width) if cross else None

    def forward(self, state, memory, queries, positions, sine=None, mask=None):
        def split(x):
            return x.unflatten(-1, (self.attn_heads, -1)).transpose(1, 2)

        q, k = self.q(state), self.k(memory)
        spatial = self.key_position(positions)
        if self.query_position is not None:
            q = q + self.query_position(queries)
            k = k + spatial
        q, k = split(q), split(k)
        if self.query_sine is not None:
            q = torch.cat((q, split(self.query_sine(sine))), dim=-1)
            k = torch.cat((k, split(spatial)), dim=-1)
        attend = ALL_ATTN_FUNCTIONS.get_interface(self.config._attn_implementation, self.eager_attn_forward)
        scaling = q.shape[-1] ** -0.5
        if self.config.scale_queries:
            q = q * scaling
            scaling = 1.0
        value, _ = attend(
            self,
            q,
            k,
            split(self.v(memory)),
            attention_mask=mask,
            scaling=scaling,
            dropout=self.attention_dropout if self.training else 0.0,
        )
        return self.out(value.flatten(-2))


class ConditionalDetrLayer(nn.Module):
    attn_cls = ConditionalDetrAttn

    def __init__(self, config, first):
        super().__init__()
        width = config.hidden_size
        self.self_attn = self.attn_cls(config)
        self.input_layernorm = nn.LayerNorm(width)
        self.cross_attn = self.attn_cls(config, cross=True, first=first)
        self.cross_attn_layer_norm = nn.LayerNorm(width)
        self.mlp = DFineFeedForward(width, config.decoder_ffn_dim, config.activation_function)
        self.pre_mlp_layernorm = nn.LayerNorm(width)

    def forward(self, state, queries, memory, spatial, sine, mask):
        state = self.input_layernorm(state + self.self_attn(state, state, queries, queries))
        cross = self.cross_attn(state, memory, queries, spatial, sine, mask)
        state = self.cross_attn_layer_norm(state + cross)
        return self.pre_mlp_layernorm(state + self.mlp(state))


class ConditionalDetrDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.layers = nn.ModuleList(ConditionalDetrLayer(config, i == 0) for i in range(config.decoder_layers))
        self.layernorm = nn.LayerNorm(width)
        self.query_scale = RegressionHead(width, width, width, 2)
        self.ref_point_head = RegressionHead(width, width, 2, 2)

    def forward(self, state, *, position_embeddings, attention_mask, memory, spatial):
        reference = self.ref_point_head(position_embeddings)
        count = state.shape[-1] // 4
        frequency = 10000 ** (torch.arange(count, device=state.device, dtype=torch.float32) / count)
        phase = reference.sigmoid().flip(-1).unsqueeze(-1) * math.tau / frequency
        sine = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-3).to(state.dtype)
        for index, layer in enumerate(self.layers):
            signal = sine * self.query_scale(state) if index else sine
            state = layer(state, position_embeddings, memory, spatial, signal, attention_mask)
        return self.layernorm(state), reference


class ConditionalDetrModel(DetrModel):
    @staticmethod
    def build_decoder(config):
        return ConditionalDetrDecoder(config)


class ConditionalDetrForObjectDetection(DetrForObjectDetection):
    config_class = ConditionalDetrConfig
    model_class = ConditionalDetrModel
    background_classes = 0

    def predict(self, state, memory):
        features, reference = state
        center, size = self.bbox_predictor(features).chunk(2, dim=-1)
        return DetrOutput(
            logits=self.class_labels_classifier(features),
            pred_boxes=torch.cat((center + reference, size), dim=-1).sigmoid(),
            last_hidden_state=features,
            encoder_last_hidden_state=memory,
        )
