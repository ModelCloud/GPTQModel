# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V2 latent-attention decoder."""

import torch
from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.mla import deepseek_v2_topk, rotate_complex_pairs
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...rope_parameters import dynamic_rope_update
from ...runtime import OutputRecorder
from ..deepseek_v3 import modeling_deepseek_v3 as mla
from .configuration_deepseek_v2 import DeepseekV2Config


class DeepseekV2RMSNorm(mla.DeepseekV3RMSNorm):
    pass


class DeepseekV2RotaryEmbedding(mla.DeepseekV3RotaryEmbedding):
    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        angles = position_ids.unsqueeze(-1).float() * self.inv_freq.float()
        return torch.polar(torch.ones_like(angles), angles) * self.attention_scaling


def apply_rotary_emb(xq, xk, freqs_cis):
    frequencies = freqs_cis.unsqueeze(1)
    return rotate_complex_pairs(xq, frequencies), rotate_complex_pairs(xk, frequencies)


class DeepseekV2Attn(mla.DeepseekV3Attn):
    norm_class = DeepseekV2RMSNorm
    rotate_queries_keys = staticmethod(apply_rotary_emb)


class DeepseekV2TopkRouter(mla.DeepseekV3TopkRouter):
    norm_topk_prob = False

    def __init__(self, config):
        nn.Module.__init__(self)
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.selection = config.expert_selection
        self.topk_method = config.topk_method
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, dtype=torch.float32))

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, self.hidden_dim)
        logits = nn.functional.linear(tokens.float(), self.weight.float())
        weights, indices = deepseek_v2_topk(
            logits, self.topk_method, self.selection.groups, self.selection.selected_groups,
            self.selection.experts_per_token, self.norm_topk_prob, self.selection.scale,
        )
        return logits, weights, indices


class DeepseekV2MLP(mla.DeepseekV3MLP):
    pass


class DeepseekV2Experts(mla.DeepseekV3Experts):
    pass


class DeepseekV2Moe(mla.DeepseekV3MoE):
    experts_class = DeepseekV2Experts
    router_class = DeepseekV2TopkRouter
    mlp_class = DeepseekV2MLP


class DeepseekV2DecoderLayer(mla.DeepseekV3DecoderLayer):
    attn_class = DeepseekV2Attn
    mlp_class = DeepseekV2MLP
    moe_class = DeepseekV2Moe
    norm_class = DeepseekV2RMSNorm


class DeepseekV2ModelBase(mla.DeepseekV3ModelBase):
    strict_fp32_patterns = ["router.weight"]

    config_class = DeepseekV2Config

    supports_experts = True

    no_split_modules = ["DeepseekV2DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": DeepseekV2DecoderLayer,
        "attentions": DeepseekV2Attn,
        "router_logits": OutputRecorder(DeepseekV2TopkRouter, index=0),
    }


class DeepseekV2Model(DeepseekV2ModelBase, mla.DeepseekV3Model):
    layer_class = DeepseekV2DecoderLayer
    rotary_class = DeepseekV2RotaryEmbedding
    norm_class = DeepseekV2RMSNorm


class DeepseekV2ForCausalLM(DeepseekV2ModelBase, mla.DeepseekV3ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = DeepseekV2Model
