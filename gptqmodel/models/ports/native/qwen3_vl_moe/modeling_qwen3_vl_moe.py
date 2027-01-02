# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL DeepStack with routed text feed-forward layers."""

from dataclasses import dataclass

from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    OutputRecorder,
)
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeModelBase, Qwen3MoeSparseMoeBlock, Qwen3MoeTopKRouter
from ..qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLTextAttn,
    Qwen3VLTextDecoderLayer,
    Qwen3VLTextModel,
    Qwen3VLVisionModel,
)
from .configuration_qwen3_vl_moe import Qwen3VLMoeConfig, Qwen3VLMoeTextConfig, Qwen3VLMoeVisionConfig


@dataclass
class Qwen3VLMoeBaseModelOutputWithPast(MultimodalMoeBaseModelOutputWithPast):
    pass


@dataclass
class Qwen3VLMoeCausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    pass


class Qwen3VLMoeModelBase(Qwen3MoeModelBase):
    config_class = Qwen3VLMoeConfig

    supports_experts = True

class Qwen3VLMoeTextDecoderLayer(Qwen3VLTextDecoderLayer):
    moe_class = Qwen3MoeSparseMoeBlock

    @staticmethod
    def is_sparse_layer(config, layer_idx):
        return (
            config.experts
            and layer_idx not in config.mlp_only_layers
            and (layer_idx + 1) % config.decoder_sparse_step == 0
        )

    @classmethod
    def build_mlp(cls, config, layer_idx):
        if cls.is_sparse_layer(config, layer_idx):
            return cls.moe_class(config)
        return super().build_mlp(config, layer_idx)


class Qwen3VLMoeTextModel(Qwen3VLTextModel, Qwen3VLMoeModelBase):
    config_class = Qwen3VLMoeTextConfig
    layer_class = Qwen3VLMoeTextDecoderLayer
    output_class = MoeModelOutputWithPast
    _can_record_outputs = {
        "hidden_states": Qwen3VLMoeTextDecoderLayer,
        "attentions": Qwen3VLTextAttn,
        "router_logits": OutputRecorder(Qwen3MoeTopKRouter, index=0),
    }


class Qwen3VLMoeVisionModel(Qwen3VLVisionModel, Qwen3VLMoeModelBase):
    config_class = Qwen3VLMoeVisionConfig


class Qwen3VLMoeModel(Qwen3VLModel, Qwen3VLMoeModelBase):
    config_class = Qwen3VLMoeConfig
    vision_class = Qwen3VLMoeVisionModel
    text_class = Qwen3VLMoeTextModel
    output_class = Qwen3VLMoeBaseModelOutputWithPast


class Qwen3VLMoeForConditionalGeneration(Qwen3VLForConditionalGeneration, Qwen3VLMoeModelBase):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen3VLMoeConfig
    composite_class = Qwen3VLMoeModel
    output_class = Qwen3VLMoeCausalLMOutputWithPast


__all__ = [
    "Qwen3VLMoeVisionModel",
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3VLMoeModel",
    "Qwen3VLMoeModelBase",
    "Qwen3VLMoeTextModel",
]
