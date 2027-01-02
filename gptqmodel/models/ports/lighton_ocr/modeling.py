# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compose the package-owned Pixtral tower and Qwen3 decoder for OCR."""

from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.mistral3.modeling_mistral3 import Mistral3ForConditionalGeneration, Mistral3Model
from .configuration import LightOnOcrConfig


class LightOnOcrModel(Mistral3Model):
    config_class = LightOnOcrConfig

    def _vision_features_for_projection(self, pixel_values, image_sizes, vision_feature_layer, **kwargs):
        output = self.vision_tower(pixel_values, image_sizes=image_sizes, return_dict=True, **kwargs)
        return output, output.last_hidden_state


class LightOnOcrForConditionalGeneration(Mistral3ForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = LightOnOcrConfig
    backbone_class = LightOnOcrModel
