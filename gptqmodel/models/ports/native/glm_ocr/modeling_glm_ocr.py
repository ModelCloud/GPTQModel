# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-OCR encoder and conditional text decoder."""

from torch import nn

from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from .. import _qwen2_vision as vision
from .._qwen2_multimodal import ConditionalGeneration
from ..glm4v.modeling_glm4v import Glm4vModel, Glm4vModelBase, Glm4vTextModel
from ..glm5_next.modeling_glm5_next import (
    Glm5NextRMSNorm,
    Glm5NextVisionAttn,
    Glm5NextVisionBlock,
    Glm5NextVisionModel,
    Glm5NextVisionPatchMerger,
)
from .configuration_glm_ocr import GlmOcrConfig, GlmOcrTextConfig, GlmOcrVisionConfig


class GlmOcrModelBase(Glm4vModelBase):
    config_class = GlmOcrConfig


class GlmOcrVisionBlock(Glm5NextVisionBlock):
    def __init__(self, config):
        nn.Module.__init__(self)
        width = config.hidden_size
        self.input_layernorm = Glm5NextRMSNorm(width, config.rms_norm_eps)
        self.post_attn_layernorm = Glm5NextRMSNorm(width, config.rms_norm_eps)
        self.self_attn = Glm5NextVisionAttn(config, width)
        self.mlp = vision.VisionMLP(config, width, True)


class GlmOcrVisionPatchMerger(Glm5NextVisionPatchMerger):
    def __init__(self, config):
        super().__init__(config, config.out_hidden_size * 3)


class GlmOcrVisionModel(Glm5NextVisionModel):
    supports_experts = False

    config_class = GlmOcrVisionConfig
    block_class = GlmOcrVisionBlock
    merger_class = GlmOcrVisionPatchMerger


class GlmOcrTextModel(Glm4vTextModel):
    config_class = GlmOcrTextConfig


class GlmOcrModel(Glm4vModel, GlmOcrModelBase):
    config_class = GlmOcrConfig
    text_class = GlmOcrTextModel
    vision_class = GlmOcrVisionModel


class GlmOcrForConditionalGeneration(ConditionalGeneration, GlmOcrModelBase):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = GlmOcrConfig
    composite_class = GlmOcrModel


__all__ = [
    "GlmOcrTextModel",
    "GlmOcrVisionModel",
    "GlmOcrModel",
    "GlmOcrModelBase",
    "GlmOcrForConditionalGeneration",
]
