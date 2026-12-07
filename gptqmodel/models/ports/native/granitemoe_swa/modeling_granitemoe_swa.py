# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite routed and shared experts with per-layer attention windows."""

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.utils.output_capturing import OutputRecorder

from ..granite_swa.modeling_granite_swa import (
    GraniteSWAAttention, GraniteSWAModel, GraniteSWAPreTrainedModel, GraniteSWARMSNorm,
    GraniteSWARotaryEmbedding, apply_rotary_pos_emb, eager_attention_forward, repeat_kv, rotate_half,
)
from ..granitemoe.modeling_granitemoe import (
    GraniteMoeDecoderLayer, GraniteMoeExperts, GraniteMoeForCausalLM, GraniteMoeMoE,
    GraniteMoePreTrainedModel, GraniteMoeTopKRouter, load_balancing_loss_func,
)
from .configuration_granitemoe_swa import GraniteMoeSWAConfig


class GraniteFlashAttentionKwargs(FlashAttentionKwargs, total=False):
    pass


class GraniteMoeSWATopKRouter(GraniteMoeTopKRouter):
    pass


class GraniteMoeSWAExperts(GraniteMoeExperts):
    pass


class GraniteMoeSWAMoE(GraniteMoeMoE):
    router_class = GraniteMoeSWATopKRouter
    experts_class = GraniteMoeSWAExperts


class GraniteMoeSWAAttention(GraniteSWAAttention):
    pass


class GraniteMoeSWARMSNorm(GraniteSWARMSNorm):
    pass


class GraniteMoeSWARotaryEmbedding(GraniteSWARotaryEmbedding):
    pass


class GraniteMoeSWAMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_size = config.hidden_size
        self.hidden_size = config.shared_intermediate_size
        self.activation = ACT2FN[config.hidden_act]
        self.input_linear = nn.Linear(self.input_size, self.hidden_size * 2, bias=False)
        self.output_linear = nn.Linear(self.hidden_size, self.input_size, bias=False)

    def forward(self, hidden_states):
        gate, values = self.input_linear(hidden_states).chunk(2, dim=-1)
        return self.output_linear(self.activation(gate) * values)


class GraniteMoeSWADecoderLayer(GraniteMoeDecoderLayer):
    attention_class = GraniteMoeSWAAttention
    norm_class = GraniteMoeSWARMSNorm
    moe_class = GraniteMoeSWAMoE

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.shared_mlp = GraniteMoeSWAMLP(config) if config.shared_intermediate_size else None

    def _feed_forward(self, values):
        routed = self.block_sparse_moe(values)
        if self.shared_mlp is not None:
            routed = routed + self.shared_mlp(values)
        return routed


class GraniteMoeSWAPreTrainedModel(GraniteSWAPreTrainedModel, GraniteMoePreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = GraniteMoeSWAConfig
    _no_split_modules = ["GraniteMoeSWADecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(GraniteMoeSWATopKRouter, index=0),
        "hidden_states": GraniteMoeSWADecoderLayer,
        "attentions": GraniteMoeSWAAttention,
    }


class GraniteMoeSWAModel(GraniteSWAModel, GraniteMoeSWAPreTrainedModel):
    config_class = GraniteMoeSWAConfig
    decoder_class = GraniteMoeSWADecoderLayer
    norm_class = GraniteMoeSWARMSNorm
    rotary_class = GraniteMoeSWARotaryEmbedding
    output_class = MoeModelOutputWithPast


class GraniteMoeSWAForCausalLM(GraniteMoeForCausalLM, GraniteMoeSWAPreTrainedModel):
    config_class = GraniteMoeSWAConfig
    model_class = GraniteMoeSWAModel


__all__ = ["GraniteMoeSWAForCausalLM", "GraniteMoeSWAModel", "GraniteMoeSWAPreTrainedModel"]
