# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from math import prod

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ..d_fine.encoder import DFineFeedForward, DFineSelfAttn
from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutput, GradientCheckpointingLayer, ImageClassifierOutput, can_return_tuple
from ..runtime import initialization as init
from ..segformer.modeling import ReducedAttn
from .checkpoint import normalize_checkpoint_state
from .configuration import PvtConfig


class PvtEmbeddings(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        inputs = config.hidden_sizes[index - 1] if index else config.channels
        width = config.hidden_sizes[index]
        size = config.patch_sizes[index]
        self.side = config.image_size // prod(config.strides[:index + 1])
        self.patch_embedding = nn.Conv2d(inputs, width, size, stride=size)
        self.patch_norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        final = index == config.encoder_blocks - 1
        self.class_embedding = nn.Parameter(torch.empty(1, 1, width)) if final else None
        self.position_embedding = nn.Parameter(torch.empty(1, self.side ** 2 + int(final), width))

    def forward(self, pixels):
        patches = self.patch_embedding(pixels.to(dtype=self.patch_embedding.weight.dtype))
        tokens = self.patch_norm(patches.flatten(2).transpose(1, 2))
        if self.class_embedding is not None:
            tokens = torch.cat((self.class_embedding.expand(tokens.shape[0], -1, -1), tokens), dim=1)
        return tokens + self.position_embedding


class PvtLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        width = config.hidden_sizes[index]
        heads = config.attn_heads[index]
        ratio = config.sr_ratios[index]
        self.side = config.image_size // prod(config.strides[:index + 1])
        self.input_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.pre_mlp_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        if ratio == 1:
            self.self_attn = DFineSelfAttn(config, width, heads, config.attention_probs_dropout_prob)
        else:
            self.self_attn = ReducedAttn(config, width, heads, ratio)
        self.mlp = DFineFeedForward(width, width * config.mlp_ratios[index], config.hidden_act)

    def forward(self, hidden_states, **kwargs):
        normalized = self.input_layernorm(hidden_states)
        if isinstance(self.self_attn, ReducedAttn):
            attended = self.self_attn(normalized, (self.side, self.side))
        else:
            attended = self.self_attn(normalized)
        states = hidden_states + attended
        return states + self.mlp(self.pre_mlp_layernorm(states))


class PvtStage(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.embedder = PvtEmbeddings(config, index)
        self.layers = nn.ModuleList(PvtLayer(config, index) for _ in range(config.depths[index]))

    def forward(self, pixels, features):
        tokens = self.embedder(pixels)
        for layer in self.layers:
            tokens = layer(tokens)
            if features is not None:
                features.append(tokens)
        if self.embedder.class_embedding is not None:
            return tokens
        return tokens.transpose(1, 2).unflatten(-1, (self.embedder.side, self.embedder.side))


class PvtEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stages = nn.ModuleList(PvtStage(config, index) for index in range(config.encoder_blocks))
        self.final_layernorm = nn.LayerNorm(config.hidden_sizes[-1], eps=config.layer_norm_eps)

    def forward(self, pixels, features):
        for stage in self.stages:
            pixels = stage(pixels, features)
        return self.final_layernorm(pixels)


class PvtBase(TypedModelBase):
    config_class = PvtConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = SDPA
    no_split_modules = ["PvtLayer"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.encoder = PvtEncoder(config)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, PvtEmbeddings):
            init.trunc_normal_(module.position_embedding, std=self.config.initializer_range)
            if module.class_embedding is not None:
                init.trunc_normal_(module.class_embedding, std=self.config.initializer_range)

    def get_input_embeddings(self):
        return self.encoder.stages[0].embedder.patch_embedding

    def encode(self, pixel_values, labels, output_hidden_states):
        if labels is not None:
            raise ValueError("PVT supports inference and activation calibration")
        size = self.config.image_size
        if pixel_values.ndim != 4 or not pixel_values.numel() or pixel_values.shape[1:] != (self.config.channels, size, size):
            raise ValueError("PVT requires a nonempty BCHW batch at the configured image size")
        features = [] if output_hidden_states else None
        encoded = self.encoder(pixel_values, features)
        return encoded, (*features, encoded) if features is not None else None


class PvtModel(PvtBase):
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=False, **kwargs):
        encoded, features = self.encode(pixel_values, labels, output_hidden_states)
        return BaseModelOutput(last_hidden_state=encoded, hidden_states=features)


class PvtForImageClassification(PvtBase):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_sizes[-1], config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=False, **kwargs):
        encoded, features = self.encode(pixel_values, labels, output_hidden_states)
        return ImageClassifierOutput(logits=self.classifier(encoded[:, 0]), hidden_states=features)
