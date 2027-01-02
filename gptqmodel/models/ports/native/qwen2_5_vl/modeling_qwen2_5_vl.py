# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2_5_VL multimodal encoder and decoder."""

from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from .._qwen2_multimodal import CompositeModel, ConditionalGeneration, MultimodalTextModel
from .._qwen2_vision import PackedVisionModel, apply_rotary_pos_emb_vision
from ..qwen2.modeling_qwen2 import Qwen2ModelBase
from .configuration_qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLTextConfig, Qwen2_5_VLVisionConfig


class Qwen2_5_VLModelBase(Qwen2ModelBase):
    config_class = Qwen2_5_VLConfig


class Qwen2_5_VLTextModel(MultimodalTextModel, Qwen2_5_VLModelBase):
    config_class = Qwen2_5_VLTextConfig


class Qwen2_5_VisionTransformerModel(PackedVisionModel, Qwen2_5_VLModelBase):
    config_class = Qwen2_5_VLVisionConfig


class Qwen2_5_VLModel(CompositeModel, Qwen2_5_VLModelBase):
    config_class = Qwen2_5_VLConfig
    vision_class = Qwen2_5_VisionTransformerModel
    text_class = Qwen2_5_VLTextModel


class Qwen2_5_VLForConditionalGeneration(ConditionalGeneration, Qwen2_5_VLModelBase):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen2_5_VLConfig
    composite_class = Qwen2_5_VLModel


__all__ = [
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen2_5_VLModel",
    "Qwen2_5_VLTextModel",
    "Qwen2_5_VLModelBase",
    "Qwen2_5_VisionTransformerModel",
    "apply_rotary_pos_emb_vision",
]
