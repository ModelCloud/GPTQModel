# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2VL multimodal encoder and decoder."""

from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from .._qwen2_multimodal import CompositeModel, ConditionalGeneration, MultimodalTextModel
from .._qwen2_vision import PackedVisionModel, apply_rotary_pos_emb_vision
from ..qwen2.modeling_qwen2 import Qwen2ModelBase
from .configuration_qwen2_vl import Qwen2VLConfig, Qwen2VLTextConfig, Qwen2VLVisionConfig


class Qwen2VLModelBase(Qwen2ModelBase):
    config_class = Qwen2VLConfig


class Qwen2VLTextModel(MultimodalTextModel, Qwen2VLModelBase):
    config_class = Qwen2VLTextConfig


class Qwen2VisionTransformerModel(PackedVisionModel, Qwen2VLModelBase):
    windowed = False
    config_class = Qwen2VLVisionConfig


class Qwen2VLModel(CompositeModel, Qwen2VLModelBase):
    config_class = Qwen2VLConfig
    vision_class = Qwen2VisionTransformerModel
    text_class = Qwen2VLTextModel


class Qwen2VLForConditionalGeneration(ConditionalGeneration, Qwen2VLModelBase):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen2VLConfig
    composite_class = Qwen2VLModel


__all__ = [
    "Qwen2VLForConditionalGeneration",
    "Qwen2VLModel",
    "Qwen2VLTextModel",
    "Qwen2VLModelBase",
    "Qwen2VisionTransformerModel",
    "apply_rotary_pos_emb_vision",
]
