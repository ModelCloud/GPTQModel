# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3_5Moe hybrid decoder and task heads."""

from dataclasses import dataclass

from torch import nn

from gptqmodel.utils.leapquant import LeapQuantGenerationMixin
from gptqmodel_torch.execution_traits import MEDIA_FORWARD, TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPooling,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    OutputRecorder,
)
from .._qwen_delta import (
    GatedDeltaNet,
    GatedRMSNorm,
    OffsetRMSNorm,
    l2norm,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)
from .._qwen_hybrid import (
    HybridAttn,
    HybridDecoderLayer,
    HybridModelBase,
    HybridMoE,
    HybridMultimodalRotaryEmbedding,
    HybridRotaryEmbedding,
    HybridTextModel,
    apply_rotary_pos_emb,
)
from ..qwen2.modeling_qwen2 import Qwen2ForCausalLM, eager_attn_forward
from ..qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from ..qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeExperts,
    Qwen3MoeForCausalLM,
    Qwen3MoeTopKRouter,
    load_balancing_loss_func,
)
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
from .configuration_qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig, Qwen3_5MoeVisionConfig


class Qwen3_5MoeRMSNorm(OffsetRMSNorm):
    pass


class Qwen3_5MoeRMSNormGated(GatedRMSNorm):
    pass


class Qwen3_5MoeMLP(Qwen2MoeMLP):
    pass


class Qwen3_5MoeAttn(HybridAttn):
    norm_class = Qwen3_5MoeRMSNorm


class Qwen3_5MoeTextRotaryEmbedding(HybridMultimodalRotaryEmbedding):
    pass


class Qwen3_5MoeGatedDeltaNet(GatedDeltaNet):
    gated_norm_class = Qwen3_5MoeRMSNormGated
    combined_projections = False


class Qwen3_5MoeTopKRouter(Qwen3MoeTopKRouter):
    pass


class Qwen3_5MoeExperts(Qwen3MoeExperts):
    pass


class Qwen3_5MoeSparseMoeBlock(HybridMoE):
    router_class = Qwen3_5MoeTopKRouter
    experts_class = Qwen3_5MoeExperts
    mlp_class = Qwen3_5MoeMLP


class Qwen3_5MoeDecoderLayer(HybridDecoderLayer):
    mlp_class = Qwen3_5MoeMLP
    moe_class = Qwen3_5MoeSparseMoeBlock
    delta_class = Qwen3_5MoeGatedDeltaNet
    attn_class = Qwen3_5MoeAttn
    norm_class = Qwen3_5MoeRMSNorm


class Qwen3_5MoeModelBase(HybridModelBase):
    config_class = Qwen3_5MoeConfig
    no_split_modules = ["Qwen3_5MoeDecoderLayer", "Qwen3_5MoeVisionBlock"]


class Qwen3_5MoeTextModel(HybridTextModel, Qwen3_5MoeModelBase):
    config_class = Qwen3_5MoeTextConfig
    norm_class = Qwen3_5MoeRMSNorm
    layer_class = Qwen3_5MoeDecoderLayer
    rotary_class = Qwen3_5MoeTextRotaryEmbedding
    multimodal = True
    _can_record_outputs = {"hidden_states": Qwen3_5MoeDecoderLayer, "attentions": Qwen3_5MoeAttn, "router_logits": OutputRecorder(Qwen3MoeTopKRouter, index=0)}
    output_class = MoeModelOutputWithPast


class Qwen3_5MoeForCausalLM(LeapQuantGenerationMixin, Qwen3MoeForCausalLM, Qwen3_5MoeModelBase):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen3_5MoeTextConfig

    def __init__(self, config):
        Qwen3_5MoeModelBase.__init__(self, config)
        self.model = Qwen3_5MoeTextModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.routed_experts = config.experts
        self.experts_per_token = config.experts_per_token
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.post_init()


@dataclass
class Qwen3_5MoeBaseModelOutputWithPast(MultimodalMoeBaseModelOutputWithPast):
    pass


@dataclass
class Qwen3_5MoeCausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    pass


class Qwen3_5MoeVisionAttn(Qwen3VLVisionAttn):
    pass


class Qwen3_5MoeVisionPatchEmbed(Qwen3VLVisionPatchEmbed):
    pass


class Qwen3_5MoeVisionPatchMerger(Qwen3VLVisionPatchMerger):
    pass


class Qwen3_5MoeVisionRotaryEmbedding(Qwen3VLVisionRotaryEmbedding):
    pass


class Qwen3_5MoeVisionMLP(Qwen3VLVisionMLP):
    pass


class Qwen3_5MoeVisionBlock(Qwen3VLVisionBlock):
    attn_class = Qwen3_5MoeVisionAttn
    mlp_class = Qwen3_5MoeVisionMLP


class Qwen3_5MoeVisionModel(Qwen3VLVisionModel, Qwen3_5MoeModelBase):
    config_class = Qwen3_5MoeVisionConfig
    has_deepstack = False
    merger_class = Qwen3_5MoeVisionPatchMerger
    rotary_class = Qwen3_5MoeVisionRotaryEmbedding
    patch_class = Qwen3_5MoeVisionPatchEmbed
    block_class = Qwen3_5MoeVisionBlock
    no_split_modules = ["Qwen3_5MoeVisionBlock"]

    vision_output_class = BaseModelOutputWithPooling


class Qwen3_5MoeModel(Qwen3VLModel, Qwen3_5MoeModelBase):
    config_class = Qwen3_5MoeConfig
    no_split_modules = Qwen3_5MoeModelBase.no_split_modules
    vision_class = Qwen3_5MoeVisionModel
    text_class = Qwen3_5MoeTextModel
    output_class = Qwen3_5MoeBaseModelOutputWithPast


class Qwen3_5MoeForConditionalGeneration(LeapQuantGenerationMixin, Qwen3VLForConditionalGeneration, Qwen3_5MoeModelBase):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = Qwen3_5MoeConfig
    no_split_modules = Qwen3_5MoeModelBase.no_split_modules
    composite_class = Qwen3_5MoeModel
    output_class = Qwen3_5MoeCausalLMOutputWithPast


__all__ = ['Qwen3_5MoeModelBase', 'Qwen3_5MoeTextModel', 'Qwen3_5MoeForCausalLM', 'Qwen3_5MoeVisionModel', 'Qwen3_5MoeModel', 'Qwen3_5MoeForConditionalGeneration']
