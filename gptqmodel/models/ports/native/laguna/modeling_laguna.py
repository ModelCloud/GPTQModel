# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Laguna attention decoder with dense, shared and routed experts."""

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.utils.output_capturing import OutputRecorder

from ..lfm2.modeling_lfm2 import Lfm2Attention, Lfm2RMSNorm, Lfm2RotaryEmbedding
from ..lfm2_moe.modeling_lfm2_moe import (
    Lfm2MoeExperts,
    Lfm2MoeForCausalLM,
    Lfm2MoeModel,
    Lfm2MoePreTrainedModel,
    Lfm2MoeTopKRouter,
)
from .configuration_laguna import LagunaConfig


class LagunaMLP(nn.Module):
    def __init__(self, c, width):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, width, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, width, bias=False)
        self.down_proj = nn.Linear(width, c.hidden_size, bias=False)
        self.act_fn = ACT2FN[c.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class LagunaTopKRouter(Lfm2MoeTopKRouter):
    def __init__(self, c):
        super().__init__(c)
        self.e_score_correction_bias = nn.Parameter(torch.zeros(c.num_experts), requires_grad=False)
        self.softcap = c.moe_router_logit_softcapping
        self.factor = c.moe_routed_scaling_factor

    def forward(self, x):
        logits = F.linear(x.float(), self.weight.float())
        if self.softcap:
            logits = (logits / self.softcap).tanh() * self.softcap
        scores = logits.sigmoid()
        indices = (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return logits, weights / weights.sum(-1, keepdim=True) * self.factor, indices


class LagunaSparseMoeBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.experts = Lfm2MoeExperts(c)
        self.experts.act_fn = ACT2FN[c.hidden_act]
        self.experts.weight_on_input = c.moe_apply_router_weight_on_input
        self.gate = LagunaTopKRouter(c)
        if c.shared_expert_intermediate_size:
            self.shared_experts = LagunaMLP(c, c.shared_expert_intermediate_size)

    def forward(self, x):
        tokens = x.reshape(-1, x.size(-1))
        _, weights, indices = self.gate(tokens)
        out = self.experts(tokens, indices, weights).reshape_as(x)
        return out + self.shared_experts(x) if hasattr(self, "shared_experts") else out


class LagunaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, c, i):
        super().__init__()
        self.self_attn = Lfm2Attention(c, i)
        self.mlp = LagunaMLP(c, c.intermediate_size) if c.mlp_layer_types[i] == "dense" else LagunaSparseMoeBlock(c)
        self.input_layernorm = Lfm2RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = Lfm2RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(self, x, attention_mask=None, position_embeddings=None, cache=None, **kwargs):
        x = x + self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask, cache=cache, **kwargs)[0]
        return x + self.mlp(self.post_attention_layernorm(x))


class LagunaRotaryEmbedding(Lfm2RotaryEmbedding):
    pass


class LagunaPreTrainedModel(Lfm2MoePreTrainedModel):
    output_class = MoeModelOutputWithPast
    norm_name = "norm"
    config_class = LagunaConfig
    _can_record_outputs = {
        "hidden_states": LagunaDecoderLayer,
        "attentions": Lfm2Attention,
        "router_logits": OutputRecorder(LagunaTopKRouter, index=0),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, LagunaTopKRouter):
            module.e_score_correction_bias.zero_()


class LagunaModel(Lfm2MoeModel, LagunaPreTrainedModel):
    config_class = LagunaConfig
    rotary_class = LagunaRotaryEmbedding
    layer_class = LagunaDecoderLayer
    norm_name = "norm"


class LagunaForCausalLM(Lfm2MoeForCausalLM, LagunaPreTrainedModel):
    config_class = LagunaConfig
    model_class = LagunaModel

    def make_output(self, out, loss, logits, attention_mask):
        aux = None
        if out.router_logits:
            scores = F.softmax(torch.cat(out.router_logits), dim=-1)
            chosen = F.one_hot(scores.topk(self.config.num_experts_per_tok).indices, self.config.num_experts).float()
            if attention_mask is None:
                token_fraction = chosen.mean(0)
                probability = scores.mean(0)
            else:
                mask = attention_mask.reshape(-1).repeat(len(out.router_logits)).float()
                token_fraction = (chosen * mask[:, None, None]).sum(0) / mask.sum()
                probability = (scores * mask[:, None]).sum(0) / mask.sum()
            aux = self.config.num_experts * (token_fraction * probability).sum()
            if loss is not None:
                loss = loss + aux * self.config.router_aux_loss_coef
        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux,
            logits=logits,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            cache=out.cache,
            router_logits=out.router_logits,
        )


__all__ = ["LagunaForCausalLM", "LagunaModel", "LagunaPreTrainedModel"]
