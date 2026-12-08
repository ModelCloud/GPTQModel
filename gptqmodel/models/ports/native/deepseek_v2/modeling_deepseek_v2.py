# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V2 latent-attention decoder."""

import torch
from torch import nn
from transformers.modeling_rope_utils import dynamic_rope_update
from transformers.utils.output_capturing import OutputRecorder

from gptqmodel_torch.mla import deepseek_v2_topk, rotate_complex_pairs

from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..deepseek_v3.modeling_deepseek_v3 import apply_rotary_pos_emb_interleave, yarn_apply_mscale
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


class DeepseekV2Attention(mla.DeepseekV3Attention):
    norm_class = DeepseekV2RMSNorm
    rotate_queries_keys = staticmethod(apply_rotary_emb)

    def forward(self, hidden_states, attention_mask=None, cache=None, position_embeddings=None, **kwargs):
        return super().forward(hidden_states, position_embeddings, attention_mask, cache, **kwargs)


class DeepseekV2TopkRouter(mla.DeepseekV3TopkRouter):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.top_k = config.num_experts_per_tok
        self.topk_method = config.topk_method
        self.num_group = config.n_group
        self.topk_group = config.topk_group
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, dtype=torch.float32))

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, self.hidden_dim)
        logits = nn.functional.linear(tokens.float(), self.weight.float())
        weights, indices = deepseek_v2_topk(
            logits, self.topk_method, self.num_group, self.topk_group,
            self.top_k, getattr(self, "norm_topk_prob", False), self.routed_scaling_factor,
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
    attention_class = DeepseekV2Attention
    mlp_class = DeepseekV2MLP
    moe_class = DeepseekV2Moe
    norm_class = DeepseekV2RMSNorm


class DeepseekV2PreTrainedModel(mla.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["gate.weight"]

    config_class = DeepseekV2Config

    @classmethod
    def _can_set_experts_implementation(cls):
        return cls.config_class is DeepseekV2Config

    _no_split_modules = ["DeepseekV2DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": DeepseekV2DecoderLayer,
        "attentions": DeepseekV2Attention,
        "router_logits": OutputRecorder(DeepseekV2TopkRouter, index=0),
    }


class DeepseekV2Model(DeepseekV2PreTrainedModel, mla.DeepseekV3Model):
    layer_class = DeepseekV2DecoderLayer
    rotary_class = DeepseekV2RotaryEmbedding
    norm_class = DeepseekV2RMSNorm


class DeepseekV2ForCausalLM(DeepseekV2PreTrainedModel, mla.DeepseekV3ForCausalLM):
    decoder_class = DeepseekV2Model
