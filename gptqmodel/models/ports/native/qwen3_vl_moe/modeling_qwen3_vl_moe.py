# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL DeepStack with routed text feed-forward layers."""

from dataclasses import dataclass

from transformers.utils.output_capturing import OutputRecorder

from ...runtime import (
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
)
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoePreTrainedModel, Qwen3MoeSparseMoeBlock, Qwen3MoeTopKRouter
from ..qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLTextAttention,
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


class Qwen3VLMoePreTrainedModel(Qwen3MoePreTrainedModel):
    config_class = Qwen3VLMoeConfig

    @classmethod
    def _can_set_experts_implementation(cls):
        return True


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


class Qwen3VLMoeTextModel(Qwen3VLTextModel, Qwen3VLMoePreTrainedModel):
    config_class = Qwen3VLMoeTextConfig
    layer_class = Qwen3VLMoeTextDecoderLayer
    output_class = MoeModelOutputWithPast
    _can_record_outputs = {
        "hidden_states": Qwen3VLMoeTextDecoderLayer,
        "attentions": Qwen3VLTextAttention,
        "router_logits": OutputRecorder(Qwen3MoeTopKRouter, index=0),
    }


class Qwen3VLMoeVisionModel(Qwen3VLVisionModel, Qwen3VLMoePreTrainedModel):
    config_class = Qwen3VLMoeVisionConfig


class Qwen3VLMoeModel(Qwen3VLModel, Qwen3VLMoePreTrainedModel):
    config_class = Qwen3VLMoeConfig
    vision_class = Qwen3VLMoeVisionModel
    text_class = Qwen3VLMoeTextModel
    output_class = Qwen3VLMoeBaseModelOutputWithPast


class Qwen3VLMoeForConditionalGeneration(Qwen3VLForConditionalGeneration, Qwen3VLMoePreTrainedModel):
    config_class = Qwen3VLMoeConfig
    composite_class = Qwen3VLMoeModel
    output_class = Qwen3VLMoeCausalLMOutputWithPast


__all__ = [
    "Qwen3VLMoeVisionModel",
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3VLMoeModel",
    "Qwen3VLMoePreTrainedModel",
    "Qwen3VLMoeTextModel",
]
