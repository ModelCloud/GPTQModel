# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2VL multimodal encoder and decoder."""

from .._qwen2_multimodal import CompositeModel, ConditionalGeneration, MultimodalTextModel
from .._qwen2_vision import AxialRotaryEmbedding, PackedVisionModel, apply_rotary_pos_emb_vision
from ..qwen2.modeling_qwen2 import Qwen2PreTrainedModel
from .configuration_qwen2_vl import Qwen2VLConfig, Qwen2VLTextConfig, Qwen2VLVisionConfig


class Qwen2VLPreTrainedModel(Qwen2PreTrainedModel):
    config_class = Qwen2VLConfig


class Qwen2VLTextModel(MultimodalTextModel, Qwen2VLPreTrainedModel):
    config_class = Qwen2VLTextConfig


class Qwen2VisionRotaryEmbedding(AxialRotaryEmbedding):
    @staticmethod
    def rotary_hidden_size(config):
        return config.embed_dim


class Qwen2VisionTransformerPretrainedModel(PackedVisionModel, Qwen2VLPreTrainedModel):
    windowed = False
    rotary_class = Qwen2VisionRotaryEmbedding
    config_class = Qwen2VLVisionConfig


class Qwen2VLModel(CompositeModel, Qwen2VLPreTrainedModel):
    config_class = Qwen2VLConfig
    vision_class = Qwen2VisionTransformerPretrainedModel
    text_class = Qwen2VLTextModel


class Qwen2VLForConditionalGeneration(ConditionalGeneration, Qwen2VLPreTrainedModel):
    config_class = Qwen2VLConfig
    composite_class = Qwen2VLModel


__all__ = [
    "Qwen2VLForConditionalGeneration",
    "Qwen2VLModel",
    "Qwen2VLTextModel",
    "Qwen2VLPreTrainedModel",
    "Qwen2VisionTransformerPretrainedModel",
    "apply_rotary_pos_emb_vision",
]
