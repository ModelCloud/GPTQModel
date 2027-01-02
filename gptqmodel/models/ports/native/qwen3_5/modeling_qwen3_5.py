# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3_5 hybrid decoder and task heads."""


from torch import nn

from gptqmodel.utils.leapquant import LeapQuantGenerationMixin
from gptqmodel_torch.execution_traits import MEDIA_FORWARD, TOKEN_FORWARD, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import BaseModelOutputWithPooling, GenericForSequenceClassification, GenericForTokenClassification
from .._qwen_delta import GatedDeltaNet, GatedRMSNorm, OffsetRMSNorm
from .._qwen_delta import l2norm as l2norm
from .._qwen_hybrid import (
    HybridAttn,
    HybridDecoderLayer,
    HybridModelBase,
    HybridMultimodalRotaryEmbedding,
    HybridTextModel,
)
from ..qwen2.modeling_qwen2 import Qwen2ForCausalLM
from ..qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from ..qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLVisionAttn,
    Qwen3VLVisionBlock,
    Qwen3VLVisionMLP,
    Qwen3VLVisionModel,
    Qwen3VLVisionPatchEmbed,
    Qwen3VLVisionPatchMerger,
    Qwen3VLVisionRotaryEmbedding,
)
from .configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig


class Qwen3_5RMSNorm(OffsetRMSNorm):
    pass


class Qwen3_5RMSNormGated(GatedRMSNorm):
    pass


class Qwen3_5MLP(Qwen2MoeMLP):
    pass


class Qwen3_5Attn(HybridAttn):
    norm_class = Qwen3_5RMSNorm


class Qwen3_5TextRotaryEmbedding(HybridMultimodalRotaryEmbedding):
    pass


class Qwen3_5GatedDeltaNet(GatedDeltaNet):
    gated_norm_class = Qwen3_5RMSNormGated
    combined_projections = False


class Qwen3_5DecoderLayer(HybridDecoderLayer):
    mlp_class = Qwen3_5MLP
    delta_class = Qwen3_5GatedDeltaNet
    attn_class = Qwen3_5Attn
    norm_class = Qwen3_5RMSNorm


class Qwen3_5ModelBase(HybridModelBase):
    supports_experts = False

    config_class = Qwen3_5Config
    no_split_modules = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"]


class Qwen3_5TextModel(HybridTextModel, Qwen3_5ModelBase):
    config_class = Qwen3_5TextConfig
    norm_class = Qwen3_5RMSNorm
    layer_class = Qwen3_5DecoderLayer
    rotary_class = Qwen3_5TextRotaryEmbedding
    multimodal = True
    _can_record_outputs = {"hidden_states": Qwen3_5DecoderLayer, "attentions": Qwen3_5Attn}


class Qwen3_5ForCausalLM(LeapQuantGenerationMixin, Qwen2ForCausalLM, Qwen3_5ModelBase):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen3_5TextConfig
    no_split_modules = Qwen3_5ModelBase.no_split_modules

    def __init__(self, config):
        Qwen3_5ModelBase.__init__(self, config)
        self.model = Qwen3_5TextModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class Qwen3_5VisionAttn(Qwen3VLVisionAttn):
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
    attn_class = Qwen3_5VisionAttn
    mlp_class = Qwen3_5VisionMLP


class Qwen3_5VisionModel(Qwen3VLVisionModel, Qwen3_5ModelBase):
    config_class = Qwen3_5VisionConfig
    has_deepstack = False
    merger_class = Qwen3_5VisionPatchMerger
    rotary_class = Qwen3_5VisionRotaryEmbedding
    patch_class = Qwen3_5VisionPatchEmbed
    block_class = Qwen3_5VisionBlock
    no_split_modules = ["Qwen3_5VisionBlock"]

    vision_output_class = BaseModelOutputWithPooling


class Qwen3_5Model(Qwen3VLModel, Qwen3_5ModelBase):
    config_class = Qwen3_5Config
    no_split_modules = Qwen3_5ModelBase.no_split_modules
    vision_class = Qwen3_5VisionModel
    text_class = Qwen3_5TextModel


class Qwen3_5ForConditionalGeneration(LeapQuantGenerationMixin, Qwen3VLForConditionalGeneration, Qwen3_5ModelBase):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen3_5Config
    no_split_modules = Qwen3_5ModelBase.no_split_modules
    composite_class = Qwen3_5Model


class Qwen3_5TextForSequenceClassification(GenericForSequenceClassification, Qwen3_5ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = Qwen3_5TextConfig

    def __init__(self, config):
        Qwen3_5ModelBase.__init__(self, config)
        self.model = Qwen3_5TextModel(config)
        self.num_labels = config.labels
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class Qwen3_5ForSequenceClassification(GenericForSequenceClassification, Qwen3_5ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = Qwen3_5Config

    def __init__(self, config):
        Qwen3_5ModelBase.__init__(self, config)
        self.model = Qwen3_5Model(config)
        self.num_labels = config.labels
        self.score = nn.Linear(config.text_config.hidden_size, config.labels, bias=False)
        self.post_init()


class Qwen3_5ForTokenClassification(GenericForTokenClassification, Qwen3_5ModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    config_class = Qwen3_5TextConfig

    def __init__(self, config):
        Qwen3_5ModelBase.__init__(self, config)
        self.model = Qwen3_5TextModel(config)
        self.num_labels = config.labels
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=True)
        self.post_init()


__all__ = ['Qwen3_5ModelBase', 'Qwen3_5TextModel', 'Qwen3_5ForCausalLM', 'Qwen3_5VisionModel', 'Qwen3_5Model', 'Qwen3_5ForConditionalGeneration', 'Qwen3_5TextForSequenceClassification', 'Qwen3_5ForSequenceClassification', 'Qwen3_5ForTokenClassification']
