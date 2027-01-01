# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FLAVA image tokens before cross-modal projection."""

import torch
from torch import nn

from gptqmodel.capabilities import EAGER

from ..depth_anything.modeling import DinoV2Embeddings, DinoV2ModelBase
from ..native.roberta.modeling_roberta import RobertaPooler
from ..runtime import BaseModelOutputWithPooling, can_return_tuple
from ..vit.modeling import ManualViTEncoder
from .configuration import FlavaImageConfig


class FlavaImageModel(DinoV2ModelBase):
    config_class = FlavaImageConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = EAGER

    def __init__(self, config):
        super().__init__(config)
        self.embedder = DinoV2Embeddings(config)
        if config.mask_token:
            self.embedder.mask_embedding = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.encoder = ManualViTEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.pooler = RobertaPooler(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embedder.patch_embedding

    @can_return_tuple
    def forward(self, pixel_values, bool_masked_pos=None, interpolate_pos_encoding=False, **kwargs):
        if not interpolate_pos_encoding and pixel_values.shape[-2:] != (self.config.image_size,) * 2:
            raise ValueError("Enable interpolation for a different image size")
        tokens = self.embedder(pixel_values, bool_masked_pos)
        hidden = self.final_layernorm(self.encoder(tokens).last_hidden_state)
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=self.pooler(hidden))
