# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3Next hybrid decoder and task heads."""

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
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts, Qwen3MoeForCausalLM, Qwen3MoeTopKRouter, load_balancing_loss_func
from .configuration_qwen3_next import Qwen3NextConfig


class Qwen3NextRMSNorm(OffsetRMSNorm):
    pass


class Qwen3NextRMSNormGated(GatedRMSNorm):
    pass


class Qwen3NextMLP(Qwen2MoeMLP):
    pass


class Qwen3NextAttention(HybridAttention):
    norm_class = Qwen3NextRMSNorm


class Qwen3NextRotaryEmbedding(HybridRotaryEmbedding):
    pass


class Qwen3NextGatedDeltaNet(GatedDeltaNet):
    gated_norm_class = Qwen3NextRMSNormGated
    combined_projections = True


class Qwen3NextTopKRouter(Qwen3MoeTopKRouter):
    pass


class Qwen3NextExperts(Qwen3MoeExperts):
    pass


class Qwen3NextSparseMoeBlock(HybridMoE):
    router_class = Qwen3NextTopKRouter
    experts_class = Qwen3NextExperts
    mlp_class = Qwen3NextMLP


class Qwen3NextDecoderLayer(HybridDecoderLayer):
    mlp_class = Qwen3NextMLP
    moe_class = Qwen3NextSparseMoeBlock
    delta_class = Qwen3NextGatedDeltaNet
    attn_class = Qwen3NextAttention
    norm_class = Qwen3NextRMSNorm


class Qwen3NextPreTrainedModel(HybridPreTrainedModel):
    config_class = Qwen3NextConfig
    _no_split_modules = ["Qwen3NextDecoderLayer", "Qwen3NextVisionBlock"]


class Qwen3NextModel(HybridTextModel, Qwen3NextPreTrainedModel):
    config_class = Qwen3NextConfig
    norm_class = Qwen3NextRMSNorm
    layer_class = Qwen3NextDecoderLayer
    rotary_class = Qwen3NextRotaryEmbedding
    multimodal = False
    _can_record_outputs = {"hidden_states": Qwen3NextDecoderLayer, "attentions": Qwen3NextAttention, "router_logits": OutputRecorder(Qwen3MoeTopKRouter, index=0)}
    output_class = MoeModelOutputWithPast


class Qwen3NextForCausalLM(LeapQuantGenerationMixin, Qwen3MoeForCausalLM, Qwen3NextPreTrainedModel):
    config_class = Qwen3NextConfig

    def __init__(self, config):
        Qwen3NextPreTrainedModel.__init__(self, config)
        self.model = Qwen3NextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.post_init()


class Qwen3NextForSequenceClassification(GenericForSequenceClassification, Qwen3NextPreTrainedModel):
    config_class = Qwen3NextConfig

    def __init__(self, config):
        Qwen3NextPreTrainedModel.__init__(self, config)
        self.model = Qwen3NextModel(config)
        self.num_labels = config.num_labels
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=False)
        self.post_init()


class Qwen3NextForTokenClassification(GenericForTokenClassification, Qwen3NextPreTrainedModel):
    config_class = Qwen3NextConfig

    def __init__(self, config):
        Qwen3NextPreTrainedModel.__init__(self, config)
        self.model = Qwen3NextModel(config)
        self.num_labels = config.num_labels
        self.dropout = nn.Dropout(getattr(config, "classifier_dropout", None) or 0.1)
        self.score = nn.Linear(config.hidden_size, config.num_labels, bias=True)
        self.post_init()


class Qwen3NextForQuestionAnswering(GenericForQuestionAnswering, Qwen3NextPreTrainedModel):
    config_class = Qwen3NextConfig

    def __init__(self, config):
        Qwen3NextPreTrainedModel.__init__(self, config)
        self.model = Qwen3NextModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


__all__ = ['Qwen3NextPreTrainedModel', 'Qwen3NextModel', 'Qwen3NextForCausalLM', 'Qwen3NextForSequenceClassification', 'Qwen3NextForTokenClassification', 'Qwen3NextForQuestionAnswering']
