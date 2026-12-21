# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp hyperconnected multimodal decoder."""

from dataclasses import dataclass

from torch import nn

from ...qwen4.modeling_qwen4 import (
    Qwen4DecoderLayer,
    Qwen4ForConditionalGeneration,
    Qwen4GenerationOutput,
    Qwen4Model,
    Qwen4MultimodalOutput,
    Qwen4TextModel,
)
from ...qwen4.modeling_qwen4 import Qwen4IndexedAttention
from ...qwen4.modeling_qwen4 import Qwen4Indexer
from .._qwen4_components import (
    Qwen4ExpPreTrainedModel,
    Qwen4ExpTextExperts,
    Qwen4ExpTextGatedDeltaNet,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextMLP,
    Qwen4ExpTextNGramEmbedding,
    Qwen4ExpTextPLELayer,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRMSNormGated,
    Qwen4ExpTextRotaryEmbedding,
    Qwen4ExpTextSparseMoeBlock,
    Qwen4ExpTextTopKRouter,
    Qwen4ExpVisionModel,
    apply_rotary_pos_emb,
    eager_attention_forward,
    load_balancing_loss_func,
)
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from .configuration_qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig


class Qwen4ExpTextQSAIndexer(Qwen4Indexer):
    pass


class Qwen4ExpTextAttention(Qwen4IndexedAttention):
    indexer_class = Qwen4ExpTextQSAIndexer


class Qwen4ExpTextDecoderLayer(Qwen4DecoderLayer):
    attention_class = Qwen4ExpTextAttention

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        # Allocate the checkpoint blocks in attention, feed-forward, PLE, residual order.
        for name in ("attn_hyper_connection", "mlp_hyper_connection"):
            self._modules[name] = self._modules.pop(name)


class Qwen4ExpTextModel(Qwen4TextModel):
    config_class = Qwen4ExpTextConfig
    layer_class = Qwen4ExpTextDecoderLayer
    _no_split_modules = ["Qwen4ExpTextDecoderLayer"]

    @classmethod
    def _can_set_experts_implementation(cls):
        return True


class Qwen4ExpForCausalLM(Qwen3MoeForCausalLM, Qwen4ExpPreTrainedModel):
    config_class = Qwen4ExpTextConfig

    def __init__(self, config):
        Qwen4ExpPreTrainedModel.__init__(self, config)
        self.model = Qwen4ExpTextModel(config)
        self.vocab_size = config.vocab
        self.num_experts = config.experts
        self.num_experts_per_tok = config.experts_per_token
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


@dataclass
class Qwen4ExpBaseModelOutputWithPast(Qwen4MultimodalOutput):
    pass


@dataclass
class Qwen4ExpCausalLMOutputWithPast(Qwen4GenerationOutput):
    pass


class Qwen4ExpModel(Qwen4Model):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    multimodal_output_class = Qwen4ExpBaseModelOutputWithPast
    config_class = Qwen4ExpConfig
    text_model_class = Qwen4ExpTextModel
    vision_model_class = Qwen4ExpVisionModel


class Qwen4ExpForConditionalGeneration(Qwen4ForConditionalGeneration):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = Qwen4ExpConfig
    model_class = Qwen4ExpModel
    generation_output_class = Qwen4ExpCausalLMOutputWithPast


__all__ = [
    "Qwen4ExpBaseModelOutputWithPast",
    "Qwen4ExpCausalLMOutputWithPast",
    "Qwen4ExpConfig",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpModel",
    "Qwen4ExpPreTrainedModel",
    "Qwen4ExpTextAttention",
    "Qwen4ExpTextConfig",
    "Qwen4ExpTextDecoderLayer",
    "Qwen4ExpTextExperts",
    "Qwen4ExpTextGatedDeltaNet",
    "Qwen4ExpTextGatedResidual",
    "Qwen4ExpTextMLP",
    "Qwen4ExpTextModel",
    "Qwen4ExpTextNGramEmbedding",
    "Qwen4ExpTextPLELayer",
    "Qwen4ExpTextQSAIndexer",
    "Qwen4ExpTextRMSNorm",
    "Qwen4ExpTextRMSNormGated",
    "Qwen4ExpTextRotaryEmbedding",
    "Qwen4ExpTextSparseMoeBlock",
    "Qwen4ExpTextTopKRouter",
    "Qwen4ExpVisionModel",
    "apply_rotary_pos_emb",
    "eager_attention_forward",
    "load_balancing_loss_func",
]
