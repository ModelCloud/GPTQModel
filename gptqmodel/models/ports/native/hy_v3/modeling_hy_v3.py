# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HYV3 checkpoint decoder implemented for GPT-QModel."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import OutputRecorder
from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..dots1.modeling_dots1 import Dots1Attn
from ..mistral import modeling_mistral as mistral
from .configuration_hy_v3 import HYV3Config


class HYV3RMSNorm(mistral.MistralRMSNorm):
    pass


class HYV3RotaryEmbedding(mla.DeepseekV3RotaryEmbedding):
    pass


class HYV3MLP(mla.DeepseekV3MLP):
    pass


class HYV3Experts(mla.DeepseekV3Experts):
    pass


class HYV3Attn(Dots1Attn):
    norm_class = HYV3RMSNorm


class HYV3TopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.experts, config.hidden_size))
        nn.init.normal_(self.weight, std=config.initializer_range)
        self.top_k = config.experts_per_token
        self.router_scaling_factor = config.router_scaling_factor

    def forward(self, hidden_states, e_score_correction_bias):
        scores = F.linear(hidden_states.reshape(-1, self.weight.size(1)).float(), self.weight.float())
        probs = scores.sigmoid()
        ids = (probs + e_score_correction_bias).topk(self.top_k, sorted=False).indices
        weights = probs.gather(1, ids)
        return scores, weights / weights.sum(-1, keepdim=True) * self.router_scaling_factor, ids


class HYV3MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.register_buffer("e_score_correction_bias", torch.zeros(config.experts))
        self.router = HYV3TopKRouter(config)
        self.experts = HYV3Experts(config)
        self.shared_experts = HYV3MLP(config, config.moe_intermediate_size * config.shared_experts)
        self.enable_moe_fp32_combine = config.enable_moe_fp32_combine

    def forward(self, hidden_states):
        _, weights, ids = self.router(hidden_states, self.e_score_correction_bias)
        routed = self.experts(hidden_states.flatten(0, 1), ids, weights).reshape_as(hidden_states)
        return routed + self.shared_experts(hidden_states)


class HYV3DecoderLayer(mistral.MistralDecoderLayer):
    def __init__(self, config, index):
        nn.Module.__init__(self)
        self.self_attn = HYV3Attn(config, index)
        self.mlp = HYV3MLP(config) if config.mlp_layer_types[index] == "dense" else HYV3MoE(config)
        self.input_layernorm = HYV3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = HYV3RMSNorm(config.hidden_size, config.rms_norm_eps)


class HYV3ModelBase(mla.DeepseekV3ModelBase):
    strict_fp32_patterns = ["e_score_correction_bias", "router.weight"]

    config_class = HYV3Config
    no_split_modules = ["HYV3DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": HYV3DecoderLayer,
        "attentions": HYV3Attn,
        "router_logits": OutputRecorder(HYV3TopKRouter, index=0),
    }


class HYV3Model(HYV3ModelBase, mla.DeepseekV3Model):
    layer_class = HYV3DecoderLayer
    rotary_class = HYV3RotaryEmbedding
    norm_class = HYV3RMSNorm


class HYV3ForCausalLM(HYV3ModelBase, mla.DeepseekV3ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = HYV3Model
