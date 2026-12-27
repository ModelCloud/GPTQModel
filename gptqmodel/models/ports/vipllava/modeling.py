# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize concatenated CLIP patch features before LLaVA projection."""

from torch import nn

from ..native.llava.modeling_llava import LlavaForConditionalGeneration, LlavaModel, LlavaMultiModalProjector
from .configuration import VipLlavaConfig


class VipLlavaMultiModalProjector(LlavaMultiModalProjector):
    def __init__(self, config):
        super().__init__(config)
        self.input_layernorm = nn.LayerNorm(self.linear_1.in_features, eps=config.projector_layernorm_eps)

    def forward(self, features):
        return super().forward(self.input_layernorm(features))


class VipLlavaModel(LlavaModel):
    config_class = VipLlavaConfig
    projector_class = VipLlavaMultiModalProjector


class VipLlavaForConditionalGeneration(LlavaForConditionalGeneration):
    config_class = VipLlavaConfig
    decoder_type = VipLlavaModel
