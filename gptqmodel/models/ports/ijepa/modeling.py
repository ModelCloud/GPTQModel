# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""I-JEPA encodes patches directly without prepending a classification token."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import Objective

from ..runtime import ImageClassifierOutput, can_return_tuple
from ..runtime import initialization as init
from ..vit.checkpoint import normalize_checkpoint_state
from ..vit_msn.modeling import ViTMSNModel
from .checkpoint import classifier_key
from .configuration import IJepaConfig


class IJepaEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.side = config.image_size // config.patch_size
        self.patch_embedding = nn.Conv2d(config.channels, config.hidden_size, config.patch_size, stride=config.patch_size)
        self.position_embedding = nn.Parameter(torch.empty(1, self.side ** 2, config.hidden_size))
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, pixel_values):
        patches = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype))
        positions = self.position_embedding
        grid = patches.shape[-2:]
        if grid != (self.side, self.side):
            spatial = positions.transpose(1, 2).unflatten(-1, (self.side, self.side))
            positions = F.interpolate(spatial, size=grid, mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)
        return self.dropout(patches.flatten(2).transpose(1, 2) + positions)


class IJepaModel(ViTMSNModel):
    config_class = IJepaConfig
    base_model_prefix = "ijepa"
    embedding_class = IJepaEmbeddings

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, IJepaEmbeddings):
            init.trunc_normal_(module.position_embedding, std=self.config.initializer_range)


class IJepaForImageClassification(IJepaModel):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, key_fn=classifier_key)

    @can_return_tuple
    def forward(self, pixel_values, labels=None, interpolate_pos_encoding=False, **kwargs):
        if labels is not None:
            raise NotImplementedError("I-JEPA supports classifier inference only")
        features = super().forward(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        logits = self.classifier(features.last_hidden_state.mean(dim=1))
        return ImageClassifierOutput(logits=logits, hidden_states=features.hidden_states, attentions=features.attentions)
