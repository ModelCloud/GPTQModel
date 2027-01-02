# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3Next hybrid decoder and task heads."""


from torch import nn

from gptqmodel.utils.leapquant import LeapQuantGenerationMixin
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    MoeModelOutputWithPast,
    OutputRecorder,
)
from .._qwen_delta import GatedDeltaNet, GatedRMSNorm, OffsetRMSNorm
from .._qwen_hybrid import (
    HybridAttn,
    HybridDecoderLayer,
    HybridModelBase,
    HybridMoE,
    HybridRotaryEmbedding,
    HybridTextModel,
)
from ..qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts, Qwen3MoeForCausalLM, Qwen3MoeTopKRouter
from .configuration_qwen3_next import Qwen3NextConfig


class Qwen3NextRMSNorm(OffsetRMSNorm):
    pass


class Qwen3NextRMSNormGated(GatedRMSNorm):
    pass


class Qwen3NextMLP(Qwen2MoeMLP):
    pass


class Qwen3NextAttn(HybridAttn):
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
    attn_class = Qwen3NextAttn
    norm_class = Qwen3NextRMSNorm


class Qwen3NextModelBase(HybridModelBase):
    config_class = Qwen3NextConfig
    no_split_modules = ["Qwen3NextDecoderLayer", "Qwen3NextVisionBlock"]


class Qwen3NextModel(HybridTextModel, Qwen3NextModelBase):
    config_class = Qwen3NextConfig
    norm_class = Qwen3NextRMSNorm
    layer_class = Qwen3NextDecoderLayer
    rotary_class = Qwen3NextRotaryEmbedding
    multimodal = False
    _can_record_outputs = {"hidden_states": Qwen3NextDecoderLayer, "attentions": Qwen3NextAttn, "router_logits": OutputRecorder(Qwen3MoeTopKRouter, index=0)}
    output_class = MoeModelOutputWithPast


class Qwen3NextForCausalLM(LeapQuantGenerationMixin, Qwen3MoeForCausalLM, Qwen3NextModelBase):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen3NextConfig

    def __init__(self, config):
        Qwen3NextModelBase.__init__(self, config)
        self.model = Qwen3NextModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.routed_experts = config.experts
        self.experts_per_token = config.experts_per_token
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.post_init()


class Qwen3NextForSequenceClassification(GenericForSequenceClassification, Qwen3NextModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = Qwen3NextConfig

    def __init__(self, config):
        Qwen3NextModelBase.__init__(self, config)
        self.model = Qwen3NextModel(config)
        self.num_labels = config.labels
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class Qwen3NextForTokenClassification(GenericForTokenClassification, Qwen3NextModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    config_class = Qwen3NextConfig

    def __init__(self, config):
        Qwen3NextModelBase.__init__(self, config)
        self.model = Qwen3NextModel(config)
        self.num_labels = config.labels
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=True)
        self.post_init()


class Qwen3NextForQuestionAnswering(GenericForQuestionAnswering, Qwen3NextModelBase):
    objective = Objective.QUESTION_ANSWERING
    config_class = Qwen3NextConfig

    def __init__(self, config):
        Qwen3NextModelBase.__init__(self, config)
        self.model = Qwen3NextModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


__all__ = ['Qwen3NextModelBase', 'Qwen3NextModel', 'Qwen3NextForCausalLM', 'Qwen3NextForSequenceClassification', 'Qwen3NextForTokenClassification', 'Qwen3NextForQuestionAnswering']
