# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CvT spatial features and classification with depthwise convolutional attention projections."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ..d_fine.encoder import DFineFeedForward, DFineSelfAttn
from ..model_entry import TypedModelBase
from ..pp_ocrv5_mobile_rec.modeling import ConvNorm
from ..runtime import GradientCheckpointingLayer, ImageClassifierOutput, ModelOutput, can_return_tuple
from ..runtime import initialization as init
from ..segformer.modeling import _pixels, _tokens
from .checkpoint import normalize_checkpoint_state
from .configuration import CvtConfig


class CvtEmbedding(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        source = config.embed_dim[index - 1] if index else config.channels
        width = config.embed_dim[index]
        self.projection = nn.Conv2d(source, width, config.patch_sizes[index], stride=config.patch_stride[index],
                                    padding=config.patch_padding[index])
        self.norm = nn.LayerNorm(width)
        self.class_embedding = nn.Parameter(torch.empty(1, 1, width)) if config.cls_token[index] else None

    def forward(self, pixels):
        features = self.projection(pixels)
        tokens = self.norm(_tokens(features))
        if self.class_embedding is not None:
            cls = self.class_embedding.expand(tokens.shape[0], -1, -1)
            tokens = torch.cat((cls, tokens), dim=1)
        return tokens, features.shape[-2:]


class CvtAttn(DFineSelfAttn):
    def __init__(self, config, index):
        width = config.embed_dim[index]
        super().__init__(config, width, config.num_heads[index], 0.0)
        kernel = config.kernel_qkv[index]
        self.spatial_q = ConvNorm(width, width, kernel, groups=width, padding=config.padding_q[index])
        kv = {"groups": width, "stride": config.stride_kv[index], "padding": config.padding_kv[index]}
        self.spatial_k = ConvNorm(width, width, kernel, **kv)
        self.spatial_v = ConvNorm(width, width, kernel, **kv)
        self.prefix = int(config.cls_token[index])
        # CvT scales attention by the full stage width across all heads.
        self.scale = width ** -0.5

    def forward(self, states, grid):
        patches = _pixels(states[:, self.prefix:], grid)

        def project(module):
            spatial = _tokens(module(patches))
            return torch.cat((states[:, :1], spatial), dim=1) if self.prefix else spatial

        return self._attend(project(self.spatial_q), project(self.spatial_k), project(self.spatial_v),
                            scaling=self.scale)


class CvtLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        width = config.embed_dim[index]
        self.input_layernorm = nn.LayerNorm(width)
        self.self_attn = CvtAttn(config, index)
        self.post_attn_layernorm = nn.LayerNorm(width)
        self.mlp = DFineFeedForward(width, int(width * config.mlp_ratio[index]), "gelu")

    def forward(self, hidden_states, grid, **kwargs):
        tokens = hidden_states + self.self_attn(self.input_layernorm(hidden_states), grid)
        return tokens + self.mlp(self.post_attn_layernorm(tokens))


class CvtStage(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.embedder = CvtEmbedding(config, index)
        self.layers = nn.ModuleList(CvtLayer(config, index) for _ in range(config.depth[index]))

    def forward(self, pixels):
        tokens, grid = self.embedder(pixels)
        for layer in self.layers:
            tokens = layer(tokens, grid=grid)
        if self.embedder.class_embedding is not None:
            return _pixels(tokens[:, 1:], grid), tokens[:, 0]
        return _pixels(tokens, grid), None


@dataclass
class CvtOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    cls_token_value: torch.Tensor | None = None
    hidden_states: tuple | None = None


class CvtBase(TypedModelBase):
    config_class = CvtConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    attn_features = SDPA
    no_split_modules = ["CvtLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.stages = nn.ModuleList(CvtStage(config, i) for i in range(3))

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, CvtEmbedding) and module.class_embedding is not None:
            init.trunc_normal_(module.class_embedding, std=self.config.initializer_range)

    def get_input_embeddings(self):
        return self.stages[0].embedder.projection

    def encode(self, pixel_values, output_hidden_states, labels):
        if labels is not None:
            raise ValueError("CvT supports inference and activation calibration")
        pixels = pixel_values.to(dtype=self.get_input_embeddings().weight.dtype)
        features = []
        for stage in self.stages:
            pixels, cls = stage(pixels)
            if output_hidden_states:
                features.append(pixels)
        return CvtOutput(last_hidden_state=pixels, cls_token_value=cls[:, None], hidden_states=tuple(features) or None)


class CvtModel(CvtBase):
    _keys_to_ignore_on_load_unexpected = [r"^(classifier|layernorm)\.(weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        return self.encode(pixel_values, output_hidden_states, labels)


class CvtForImageClassification(CvtBase):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.layernorm = nn.LayerNorm(config.embed_dim[-1])
        self.classifier = nn.Linear(config.embed_dim[-1], config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        encoded = self.encode(pixel_values, output_hidden_states, labels)
        logits = self.classifier(self.layernorm(encoded.cls_token_value[:, 0]))
        return ImageClassifierOutput(logits=logits, hidden_states=encoded.hidden_states)
