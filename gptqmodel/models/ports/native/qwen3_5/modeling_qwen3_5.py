# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3_5 hybrid decoder and task heads."""

from dataclasses import dataclass

from torch import nn
from transformers.modeling_layers import GenericForQuestionAnswering, GenericForSequenceClassification, GenericForTokenClassification
from transformers.modeling_outputs import BaseModelOutputWithPooling, MoeModelOutputWithPast, MultimodalMoeBaseModelOutputWithPast, MultimodalMoeCausalLMOutputWithPast
from transformers.utils.output_capturing import OutputRecorder

from gptqmodel.utils.leapquant import LeapQuantGenerationMixin

from .._qwen_delta import GatedDeltaNet, GatedRMSNorm, OffsetRMSNorm, l2norm, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
from .._qwen_hybrid import HybridAttention, HybridDecoderLayer, HybridMoE, HybridMultimodalRotaryEmbedding, HybridPreTrainedModel, HybridRotaryEmbedding, HybridTextModel, apply_rotary_pos_emb
from ..qwen2.modeling_qwen2 import Qwen2ForCausalLM, eager_attention_forward
from ..qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM, Qwen3MoeTopKRouter, load_balancing_loss_func
from ..qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionRotaryEmbedding, Qwen3VLVisionMLP, Qwen3VLForConditionalGeneration, Qwen3VLModel, Qwen3VLVisionModel,
    Qwen3VLVisionAttention, Qwen3VLVisionBlock,
    Qwen3VLVisionPatchEmbed, Qwen3VLVisionPatchMerger,
)
from .configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig


class Qwen3_5RMSNorm(OffsetRMSNorm):
    pass


class Qwen3_5RMSNormGated(GatedRMSNorm):
    pass


class Qwen3_5MLP(Qwen2MoeMLP):
    pass


class Qwen3_5Attention(HybridAttention):
    norm_class = Qwen3_5RMSNorm


class Qwen3_5TextRotaryEmbedding(HybridMultimodalRotaryEmbedding):
    pass


class Qwen3_5GatedDeltaNet(GatedDeltaNet):
    gated_norm_class = Qwen3_5RMSNormGated
    combined_projections = False


class Qwen3_5DecoderLayer(HybridDecoderLayer):
    mlp_class = Qwen3_5MLP
    delta_class = Qwen3_5GatedDeltaNet
    attn_class = Qwen3_5Attention
    norm_class = Qwen3_5RMSNorm


class Qwen3_5PreTrainedModel(HybridPreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return False

    config_class = Qwen3_5Config
    _no_split_modules = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"]


class Qwen3_5TextModel(HybridTextModel, Qwen3_5PreTrainedModel):
    config_class = Qwen3_5TextConfig
    norm_class = Qwen3_5RMSNorm
    layer_class = Qwen3_5DecoderLayer
    rotary_class = Qwen3_5TextRotaryEmbedding
    multimodal = True
    _can_record_outputs = {"hidden_states": Qwen3_5DecoderLayer, "attentions": Qwen3_5Attention}


class Qwen3_5ForCausalLM(LeapQuantGenerationMixin, Qwen2ForCausalLM, Qwen3_5PreTrainedModel):
    config_class = Qwen3_5TextConfig
    _no_split_modules = Qwen3_5PreTrainedModel._no_split_modules

    def __init__(self, config):
        Qwen3_5PreTrainedModel.__init__(self, config)
        self.model = Qwen3_5TextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()


class Qwen3_5VisionAttention(Qwen3VLVisionAttention):
    pass


class Qwen3_5VisionPatchEmbed(Qwen3VLVisionPatchEmbed):
    pass


class Qwen3_5VisionPatchMerger(Qwen3VLVisionPatchMerger):
    pass


class Qwen3_5VisionRotaryEmbedding(Qwen3VLVisionRotaryEmbedding):
    pass


class Qwen3_5VisionMLP(Qwen3VLVisionMLP):
    pass


class Qwen3_5VisionBlock(Qwen3VLVisionBlock):
    attention_class = Qwen3_5VisionAttention
    mlp_class = Qwen3_5VisionMLP


class Qwen3_5VisionModel(Qwen3VLVisionModel, Qwen3_5PreTrainedModel):
    config_class = Qwen3_5VisionConfig
    has_deepstack = False
    merger_class = Qwen3_5VisionPatchMerger
    rotary_class = Qwen3_5VisionRotaryEmbedding
    patch_class = Qwen3_5VisionPatchEmbed
    block_class = Qwen3_5VisionBlock
    _no_split_modules = ["Qwen3_5VisionBlock"]

    vision_output_class = BaseModelOutputWithPooling


class Qwen3_5Model(Qwen3VLModel, Qwen3_5PreTrainedModel):
    config_class = Qwen3_5Config
    _no_split_modules = Qwen3_5PreTrainedModel._no_split_modules
    vision_class = Qwen3_5VisionModel
    text_class = Qwen3_5TextModel


class Qwen3_5ForConditionalGeneration(LeapQuantGenerationMixin, Qwen3VLForConditionalGeneration, Qwen3_5PreTrainedModel):
    config_class = Qwen3_5Config
    _no_split_modules = Qwen3_5PreTrainedModel._no_split_modules
    composite_class = Qwen3_5Model


class Qwen3_5TextForSequenceClassification(GenericForSequenceClassification, Qwen3_5PreTrainedModel):
    config_class = Qwen3_5TextConfig

    def __init__(self, config):
        Qwen3_5PreTrainedModel.__init__(self, config)
        self.model = Qwen3_5TextModel(config)
        self.num_labels = config.num_labels
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=False)
        self.post_init()


class Qwen3_5ForSequenceClassification(GenericForSequenceClassification, Qwen3_5PreTrainedModel):
    config_class = Qwen3_5Config

    def __init__(self, config):
        Qwen3_5PreTrainedModel.__init__(self, config)
        self.model = Qwen3_5Model(config)
        self.num_labels = config.num_labels
        self.score = nn.Linear(config.text_config.hidden_size, config.num_labels, bias=False)
        self.post_init()


class Qwen3_5ForTokenClassification(GenericForTokenClassification, Qwen3_5PreTrainedModel):
    config_class = Qwen3_5TextConfig

    def __init__(self, config):
        Qwen3_5PreTrainedModel.__init__(self, config)
        self.model = Qwen3_5TextModel(config)
        self.num_labels = config.num_labels
        self.dropout = nn.Dropout(getattr(config, "classifier_dropout", None) or 0.1)
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=True)
        self.post_init()


__all__ = ['Qwen3_5PreTrainedModel', 'Qwen3_5TextModel', 'Qwen3_5ForCausalLM', 'Qwen3_5VisionModel', 'Qwen3_5Model', 'Qwen3_5ForConditionalGeneration', 'Qwen3_5TextForSequenceClassification', 'Qwen3_5ForSequenceClassification', 'Qwen3_5ForTokenClassification']
