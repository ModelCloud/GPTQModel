# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import Objective

from ..backbone import BackboneOutput
from ..depth_anything.modeling import DinoV2Attn, DinoV2Embeddings, DinoV2Encoder, DinoV2ModelBase
from ..runtime import BaseModelOutputWithPooling, ImageClassifierOutput, can_return_tuple, capture_outputs
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import Dinov2Config, Dinov2WithRegistersConfig


class Dinov2Model(DinoV2ModelBase):
    config_class = Dinov2Config
    embedding_class = DinoV2Embeddings
    main_input_name = "pixel_values"
    base_model_prefix = "dinov2"
    input_modalities = ("image",)
    attn_features = DinoV2ModelBase.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["DinoV2Layer"]
    _can_record_outputs = {"attentions": DinoV2Attn}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embedder = self.embedding_class(config)
        self.encoder = DinoV2Encoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embedder.patch_embedding

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, bool_masked_pos=None, output_hidden_states=None, **kwargs):
        if pixel_values.ndim != 4 or min(pixel_values.shape[-2:]) < self.config.patch_size:
            raise ValueError("DINOv2 expects batched images containing at least one patch")
        tokens = self.embedder(pixel_values, bool_masked_pos)
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features, states = self.encoder(tokens, trace=trace)
        hidden = self.final_layernorm(features[-1])
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=hidden[:, 0], hidden_states=states)


class Dinov2RegisterEmbeddings(DinoV2Embeddings):
    def __init__(self, config):
        super().__init__(config)
        self.antialias = config.interpolate_antialias
        self.register_embedding = nn.Parameter(torch.empty(1, config.num_register_tokens, config.hidden_size))

    def forward(self, pixel_values, bool_masked_pos=None):
        tokens = super().forward(pixel_values, bool_masked_pos)
        registers = self.register_embedding.expand(tokens.shape[0], -1, -1)
        return torch.cat((tokens[:, :1], registers, tokens[:, 1:]), dim=1)


class Dinov2WithRegistersModel(Dinov2Model):
    config_class = Dinov2WithRegistersConfig
    base_model_prefix = "dinov2_with_registers"
    embedding_class = Dinov2RegisterEmbeddings

    def __init__(self, config):
        super().__init__(config)
        self.patch_start = 1 + config.num_register_tokens

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Dinov2RegisterEmbeddings):
            init.zeros_(module.register_embedding)


class Dinov2ClassifierMixin:
    patch_start = 1

    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(2 * config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        features = super().forward(pixel_values, return_dict=True, **kwargs)
        tokens = features.last_hidden_state
        pooled = torch.cat((tokens[:, 0], tokens[:, self.patch_start:].mean(dim=1)), dim=-1)
        return ImageClassifierOutput(
            logits=self.classifier(pooled), hidden_states=features.hidden_states, attentions=features.attentions,
        )


class Dinov2ForImageClassification(Dinov2ClassifierMixin, Dinov2Model):
    objective = Objective.IMAGE_CLASSIFICATION
    pass


class Dinov2WithRegistersForImageClassification(Dinov2ClassifierMixin, Dinov2WithRegistersModel):
    objective = Objective.IMAGE_CLASSIFICATION
    pass


class Dinov2BackboneMixin:
    patch_start = 1

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, output_hidden_states=None, **kwargs):
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        stem = self.embedder(pixel_values)
        features, states = self.encoder(stem, trace=trace)
        if 0 in self.encoder.out_indices:
            features.insert(0, stem)
        if self.config.apply_layernorm:
            features = [self.final_layernorm(feature) for feature in features]
        if self.config.reshape_hidden_states:
            grid = tuple(size // self.config.patch_size for size in pixel_values.shape[-2:])
            features = [
                feature[:, self.patch_start:].unflatten(1, grid).permute(0, 3, 1, 2).contiguous()
                for feature in features
            ]
        return BackboneOutput(feature_maps=tuple(features), hidden_states=states)


class Dinov2Backbone(Dinov2BackboneMixin, Dinov2Model):
    pass


class Dinov2WithRegistersBackbone(Dinov2BackboneMixin, Dinov2WithRegistersModel):
    pass
