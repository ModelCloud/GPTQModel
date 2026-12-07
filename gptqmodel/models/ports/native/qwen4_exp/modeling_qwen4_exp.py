# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp hyperconnected multimodal decoder."""
from torch import nn

from ...qwen4.modeling_qwen4 import Qwen4DecoderLayer, Qwen4ForConditionalGeneration, Qwen4Indexer as Qwen4ExpTextQSAIndexer, Qwen4IndexedAttention as Qwen4ExpTextAttention, Qwen4Model, Qwen4TextModel
from .._qwen4_components import (
    Qwen4ExpPreTrainedModel, Qwen4ExpTextExperts, Qwen4ExpTextGatedDeltaNet, Qwen4ExpTextGatedResidual,
    Qwen4ExpTextMLP, Qwen4ExpTextNGramEmbedding, Qwen4ExpTextPLELayer, Qwen4ExpTextRMSNorm, Qwen4ExpTextRMSNormGated,
    Qwen4ExpTextRotaryEmbedding, Qwen4ExpTextSparseMoeBlock, Qwen4ExpTextTopKRouter, Qwen4ExpVisionModel,
    apply_rotary_pos_emb, eager_attention_forward, load_balancing_loss_func,
)
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from .configuration_qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig


class Qwen4ExpTextDecoderLayer(Qwen4DecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        # Allocate the checkpoint blocks in attention, feed-forward, PLE, residual order.
        for name in ("attn_hyper_connection", "mlp_hyper_connection"):
            self._modules[name] = self._modules.pop(name)


class Qwen4ExpTextModel(Qwen4TextModel):
    config_class = Qwen4ExpTextConfig
    layer_class = Qwen4ExpTextDecoderLayer
    _no_split_modules = ["Qwen4ExpTextDecoderLayer"]


class Qwen4ExpForCausalLM(Qwen3MoeForCausalLM, Qwen4ExpPreTrainedModel):
    config_class = Qwen4ExpTextConfig

    def __init__(self, config):
        Qwen4ExpPreTrainedModel.__init__(self, config)
        self.model = Qwen4ExpTextModel(config)
        self.vocab_size = config.vocab_size
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()


class Qwen4ExpModel(Qwen4Model):
    config_class = Qwen4ExpConfig
    text_model_class = Qwen4ExpTextModel
    vision_model_class = Qwen4ExpVisionModel


class Qwen4ExpForConditionalGeneration(Qwen4ForConditionalGeneration):
    config_class = Qwen4ExpConfig
    model_class = Qwen4ExpModel
