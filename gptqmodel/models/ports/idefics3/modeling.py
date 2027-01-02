# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Condition a native Llama decoder on projected image patch groups."""

from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.idefics2.modeling_idefics2 import Idefics2ForConditionalGeneration, Idefics2Model
from ..native.smolvlm.modeling_smolvlm import SmolVLMConnector, SmolVLMVisionTransformer
from .configuration import Idefics3Config, Idefics3VisionConfig


class Idefics3VisionTransformer(SmolVLMVisionTransformer):
    config_class = Idefics3VisionConfig


class Idefics3Model(Idefics2Model):
    config_class = Idefics3Config
    vision_type = Idefics3VisionTransformer
    connector_type = SmolVLMConnector

    @staticmethod
    def image_sequence_length(config):
        return config.image_sequence_length

    def project_patches(self, hidden, patch_mask):
        return self.connector(hidden)


class Idefics3ForConditionalGeneration(Idefics2ForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = Idefics3Config
    decoder_type = Idefics3Model
