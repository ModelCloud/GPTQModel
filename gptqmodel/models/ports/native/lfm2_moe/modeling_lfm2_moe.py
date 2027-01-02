# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mixture-of-experts Liquid decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import MoeCausalLMOutputWithPast, MoeModelOutputWithPast, OutputRecorder, use_experts_implementation
from ...runtime import initialization as init
from ..lfm2.modeling_lfm2 import (
    Lfm2Attn,
    Lfm2DecoderLayer,
    Lfm2ForCausalLM,
    Lfm2MLP,
    Lfm2Model,
    Lfm2ModelBase,
)
from .configuration_lfm2_moe import Lfm2MoeConfig


@use_experts_implementation
class Lfm2MoeExperts(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(c.experts, 2 * c.moe_intermediate_size, c.hidden_size))
        self.down = nn.Parameter(torch.empty(c.experts, c.hidden_size, c.moe_intermediate_size))
        self.act_fn = F.silu
        self.num_experts = c.experts
        self.weight_on_input = False

    @property
    def down_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``down_proj``."""
        return self.down

    def forward(self, x, indices, weights):
        out = torch.zeros_like(x)
        for i in range(self.down.shape[0]):
            token, slot = torch.where(indices == i)
            scale = weights[token, slot, None].to(x.dtype)
            features = x[token] * scale if self.weight_on_input else x[token]
            gate, up = F.linear(features, self.gate_up_proj[i]).chunk(2, -1)
            result = F.linear(self.act_fn(gate) * up, self.down[i])
            out.index_add_(0, token, result if self.weight_on_input else result * scale)
        return out


class Lfm2MoeTopKRouter(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c.experts, c.hidden_size))
        self.top_k = c.experts_per_token
        self.normalize = c.norm_topk_prob
        self.factor = c.routed_scaling_factor

    def forward(self, x, expert_bias=None):
        logits = F.linear(x, self.weight)
        weights = logits.sigmoid()
        scores = weights if expert_bias is None else weights + expert_bias
        indices = scores.topk(self.top_k, dim=-1).indices
        weights = weights.gather(-1, indices)
        if self.normalize:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-6)
        return logits, weights * self.factor, indices


class Lfm2MoeSparseMoeBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.register_buffer("expert_bias", torch.zeros(c.experts) if c.use_expert_bias else None)
        self.experts = Lfm2MoeExperts(c)
        self.router = Lfm2MoeTopKRouter(c)

    def forward(self, x):
        tokens = x.reshape(-1, x.shape[-1])
        _, weights, indices = self.router(tokens, self.expert_bias)
        return self.experts(tokens, indices, weights).reshape_as(x)


class Lfm2MoeDecoderLayer(Lfm2DecoderLayer):
    def make_ffn(self, c, index):
        return Lfm2MLP(c) if index < c.dense_layers else Lfm2MoeSparseMoeBlock(c)


class Lfm2MoeModelBase(Lfm2ModelBase):
    supports_experts = True

    config_class = Lfm2MoeConfig
    _can_record_outputs = {
        "hidden_states": Lfm2MoeDecoderLayer,
        "attentions": Lfm2Attn,
        "router_logits": OutputRecorder(Lfm2MoeTopKRouter, index=0),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (Lfm2MoeExperts, Lfm2MoeTopKRouter)):
            for p in module.parameters(recurse=False):
                init.normal_(p, std=self.config.initializer_range)
        if isinstance(module, Lfm2MoeSparseMoeBlock) and module.expert_bias is not None:
            init.zeros_(module.expert_bias)


class Lfm2MoeModel(Lfm2Model, Lfm2MoeModelBase):
    supports_experts = True
    config_class = Lfm2MoeConfig
    layer_class = Lfm2MoeDecoderLayer
    output_class = MoeModelOutputWithPast


class Lfm2MoeForCausalLM(Lfm2ForCausalLM, Lfm2MoeModelBase):
    supports_experts = True
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Lfm2MoeConfig
    model_class = Lfm2MoeModel

    def make_output(self, out, loss, logits, attention_mask):
        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            cache=out.cache,
            router_logits=out.router_logits,
        )


__all__ = ["Lfm2MoeForCausalLM", "Lfm2MoeModel", "Lfm2MoeModelBase"]
