# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Overlapping patches, spatially reduced attention and classification or segmentation heads."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ..d_fine.encoder import DFineFeedForward, DFineSelfAttn
from ..model_entry import TypedModelBase
from ..runtime import (
    BaseModelOutput,
    GradientCheckpointingLayer,
    ModelOutput,
    SequenceClassifierOutput,
    can_return_tuple,
)
from .checkpoint import normalize_checkpoint_state
from .configuration import SegformerConfig


def _pixels(tokens, shape):
    return tokens.transpose(1, 2).unflatten(-1, shape)


def _tokens(feature):
    return feature.flatten(2).transpose(1, 2)


class ReducedAttn(DFineSelfAttn):
    def __init__(self, config, width, heads, ratio):
        super().__init__(config, width, heads, config.attention_probs_dropout_prob)
        self.reduction = nn.Conv2d(width, width, ratio, stride=ratio)
        self.norm = nn.LayerNorm(width, eps=config.encoder_norm_eps)

    def forward(self, states, shape):
        memory = self.norm(_tokens(self.reduction(_pixels(states, shape))))

        return self._attend(states, memory, memory)


class SpatialMLP(DFineFeedForward):
    def __init__(self, width, inner, activation):
        super().__init__(width, inner, activation)
        self.depthwise = nn.Conv2d(inner, inner, 3, padding=1, groups=inner)

    def forward(self, states, shape):
        spatial = self.depthwise(_pixels(self.up(states), shape))
        return self.down(self.act_fn(_tokens(spatial)))


class SegformerLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        width = config.hidden_sizes[index]
        heads = config.attn_heads[index]
        ratio = config.sr_ratios[index]
        self.input_layernorm = nn.LayerNorm(width, eps=config.encoder_norm_eps)
        self.pre_mlp_layernorm = nn.LayerNorm(width, eps=config.encoder_norm_eps)
        if ratio == 1:
            self.self_attn = DFineSelfAttn(config, width, heads, config.attention_probs_dropout_prob)
        else:
            self.self_attn = ReducedAttn(config, width, heads, ratio)
        self.mlp = SpatialMLP(width, width * config.mlp_ratios[index], config.hidden_act)

    def forward(self, hidden_states, **kwargs):
        shape = hidden_states.shape[-2:]
        tokens = _tokens(hidden_states)
        normalized = self.input_layernorm(tokens)
        if isinstance(self.self_attn, ReducedAttn):
            tokens = tokens + self.self_attn(normalized, shape)
        else:
            tokens = tokens + self.self_attn(normalized)
        return _pixels(tokens + self.mlp(self.pre_mlp_layernorm(tokens), shape), shape)


class SegformerStage(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        inputs = config.hidden_sizes[index - 1] if index else config.channels
        width = config.hidden_sizes[index]
        kernel = config.patch_sizes[index]
        self.patch_embedding = nn.Conv2d(inputs, width, kernel, stride=config.strides[index], padding=kernel // 2)
        self.patch_norm = nn.LayerNorm(width, eps=config.encoder_norm_eps)
        self.layers = nn.ModuleList(SegformerLayer(config, index) for _ in range(config.depths[index]))
        self.norm = nn.LayerNorm(width, eps=config.encoder_norm_eps)

    def forward(self, state):
        patches = self.patch_embedding(state)
        shape = patches.shape[-2:]
        state = _pixels(self.patch_norm(_tokens(patches)), shape)
        for layer in self.layers:
            state = layer(state)
        return _pixels(self.norm(_tokens(state)), shape)


class SegformerEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stages = nn.ModuleList(SegformerStage(config, index) for index in range(config.encoder_blocks))

    def forward(self, pixels):
        features = []
        for stage in self.stages:
            pixels = stage(pixels)
            features.append(pixels)
        return tuple(features)


class SegformerHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.decoder_hidden_size
        self.projections = nn.ModuleList(nn.Linear(channels, width) for channels in config.hidden_sizes)
        self.linear_fuse = nn.Conv2d(width * config.encoder_blocks, width, 1, bias=False)
        self.batch_norm = nn.BatchNorm2d(width)
        self.dropout = nn.Dropout(config.classifier_dropout_prob)
        self.classifier = nn.Conv2d(width, config.num_labels, 1)

    def forward(self, features):
        pyramid = []
        for feature, project in zip(features, self.projections, strict=True):
            projected = _pixels(project(_tokens(feature)), feature.shape[-2:])
            pyramid.append(F.interpolate(projected, size=features[0].shape[-2:], mode="bilinear", align_corners=False))
        fused = self.linear_fuse(torch.cat(pyramid[::-1], dim=1))
        return self.classifier(self.dropout(self.batch_norm(fused).relu()))


@dataclass
class SegformerOutput(ModelOutput):
    logits: torch.Tensor | None = None
    hidden_states: tuple | None = None


class SegformerBase(TypedModelBase):
    config_class = SegformerConfig
    main_input_name = "pixel_values"
    attn_features = SDPA
    no_split_modules = ["SegformerLayer"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.encoder = SegformerEncoder(config)

    def get_input_embeddings(self):
        return self.encoder.stages[0].patch_embedding

    def encode(self, pixel_values, labels):
        if labels is not None:
            raise ValueError("This model supports inference and activation calibration")
        if pixel_values.ndim != 4 or not pixel_values.numel():
            raise ValueError("Expected a nonempty BCHW image batch")
        return self.encoder(pixel_values)


class SegformerModel(SegformerBase):
    input_modalities = ("image",)
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=None, **kwargs):
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features = self.encode(pixel_values, labels)
        return BaseModelOutput(last_hidden_state=features[-1], hidden_states=features if trace else None)


class SegformerForSemanticSegmentation(SegformerBase):
    objective = Objective.SEMANTIC_SEGMENTATION
    def __init__(self, config):
        super().__init__(config)
        self.decode_head = SegformerHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=False, **kwargs):
        features = self.encode(pixel_values, labels)
        return SegformerOutput(logits=self.decode_head(features), hidden_states=features if output_hidden_states else None)


class SegformerForImageClassification(SegformerBase):
    objective = Objective.IMAGE_CLASSIFICATION
    input_modalities = ("image",)

    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_sizes[-1], config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=False, **kwargs):
        features = self.encode(pixel_values, labels)
        return SequenceClassifierOutput(
            logits=self.classifier(features[-1].mean(dim=(-2, -1))),
            hidden_states=features if output_hidden_states else None,
        )
