# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-OCR encoder and conditional text decoder."""

import copy

from .._qwen2_multimodal import ConditionalGeneration
from ..glm4v.modeling_glm4v import Glm4vModel, Glm4vPreTrainedModel, Glm4vTextDecoderLayer, Glm4vTextModel
from ..glm5_next.modeling_glm5_next import Glm5NextVisionModel
from .configuration_glm_ocr import GlmOcrConfig, GlmOcrTextConfig, GlmOcrVisionConfig


class GlmOcrPreTrainedModel(Glm4vPreTrainedModel):
    config_class = GlmOcrConfig


class GlmOcrVisionModel(Glm5NextVisionModel):
    config_class = GlmOcrVisionConfig

    def __init__(self, config):
        encoder = copy.copy(config)
        encoder.projection_intermediate_size = config.hidden_size
        encoder.swiglu_limit = float("inf")
        super().__init__(encoder)


class GlmOcrTextDecoderLayer(Glm4vTextDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        for proj in (self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj):
            proj.register_parameter("bias", None)


class GlmOcrTextModel(Glm4vTextModel):
    config_class = GlmOcrTextConfig
    layer_class = GlmOcrTextDecoderLayer


class GlmOcrModel(Glm4vModel, GlmOcrPreTrainedModel):
    config_class = GlmOcrConfig
    text_class = GlmOcrTextModel
    vision_class = GlmOcrVisionModel


class GlmOcrForConditionalGeneration(ConditionalGeneration, GlmOcrPreTrainedModel):
    config_class = GlmOcrConfig
    composite_class = GlmOcrModel


__all__ = [
    "GlmOcrTextModel",
    "GlmOcrVisionModel",
    "GlmOcrModel",
    "GlmOcrPreTrainedModel",
    "GlmOcrForConditionalGeneration",
]
