# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Command A+ decoder with dense prefix layers and routed feed-forward experts."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import initialization as init
from gptqmodel_torch.activations import ACT2FN
from transformers.integrations.moe import use_experts_implementation
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast, MoeCausalLMOutputWithPast
from transformers.utils.output_capturing import OutputRecorder

from ..cohere2.modeling_cohere2 import (
    Cohere2Attention,
    Cohere2DecoderLayer,
    Cohere2ForCausalLM,
    Cohere2LayerNorm,
    Cohere2Model,
    Cohere2PreTrainedModel,
    Cohere2RotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
    rotate_half,
)
from .configuration_cohere2_moe import Cohere2MoeConfig


class Cohere2MoeLayerNorm(Cohere2LayerNorm):
    pass


class Cohere2MoeRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        x = hidden_states.float()
        return self.weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)).to(
            hidden_states.dtype
        )


def _norm(config):
    if config.rms_norm_eps is not None:
        return Cohere2MoeRMSNorm(config.hidden_size, config.rms_norm_eps)
    return Cohere2MoeLayerNorm(config.hidden_size, config.layer_norm_eps)


class Cohere2MoeMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        width = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.down_proj = nn.Linear(width, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


@use_experts_implementation
class Cohere2MoeExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.intermediate_size
        self.num_experts = config.num_experts
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        mixed = torch.zeros_like(hidden_states)
        for index in range(self.num_experts):
            slot, token = torch.where(top_k_index.T == index)
            if token.numel():
                gate, up = F.linear(hidden_states[token], self.gate_up_proj[index]).chunk(2, dim=-1)
                selected = F.linear(self.act_fn(gate) * up, self.down_proj[index])
                mixed.index_add_(0, token, (selected * top_k_weights[token, slot, None]).to(mixed.dtype))
        return mixed


class Cohere2MoeTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.hidden_size))
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.expert_selection_fn = config.expert_selection_fn
        self.norm_topk_prob = config.norm_topk_prob

    def forward(self, hidden_states):
        logits = F.linear(hidden_states, self.weight)
        if self.expert_selection_fn == "softmax":
            scores, ids = logits.topk(self.top_k, dim=-1)
            weights = scores.softmax(dim=-1, dtype=torch.float32)
        elif self.expert_selection_fn == "sigmoid":
            weights, ids = logits.float().sigmoid().topk(self.top_k, dim=-1)
            if self.norm_topk_prob:
                weights = weights / weights.sum(-1, keepdim=True)
        else:
            raise ValueError(f"Unknown expert selection function {self.expert_selection_fn!r}")
        return logits, weights.to(hidden_states.dtype), ids


class Cohere2MoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_shared_experts = config.num_shared_experts
        self.shared_expert_combination_strategy = config.shared_expert_combination_strategy
        self.gate = Cohere2MoeTopKRouter(config)
        self.experts = Cohere2MoeExperts(config)
        if self.num_shared_experts:
            self.shared_experts = Cohere2MoeMLP(config, self.num_shared_experts * config.intermediate_size)

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, hidden_states.size(-1))
        _, weights, ids = self.gate(flat)
        output = self.experts(flat, ids, weights)
        if self.num_shared_experts:
            output = output + self.shared_experts(flat)
            if self.shared_expert_combination_strategy == "average":
                output = output * 0.5
        return output.reshape_as(hidden_states)


class Cohere2MoeAttention(Cohere2Attention):
    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx)
        self.force_rope = config.mlp_layer_types[layer_idx] == "dense"


class Cohere2MoeRotaryEmbedding(Cohere2RotaryEmbedding):
    pass


class Cohere2MoeDecoderLayer(Cohere2DecoderLayer):
    def __init__(self, config, layer_idx):
        GradientCheckpointingLayer.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = Cohere2MoeAttention(config, layer_idx)
        if config.mlp_layer_types[layer_idx] == "dense":
            self.mlp = Cohere2MoeMLP(config, config.prefix_dense_intermediate_size)
        else:
            self.mlp = Cohere2MoeSparseMoeBlock(config)
        self.input_layernorm = _norm(config)


class Cohere2MoePreTrainedModel(Cohere2PreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        # Dense Cohere classes can cache a negative answer before this family loads.
        return True

    config_class = Cohere2MoeConfig
    _no_split_modules = ["Cohere2MoeDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": Cohere2MoeDecoderLayer,
        "attentions": Cohere2MoeAttention,
        "router_logits": OutputRecorder(Cohere2MoeTopKRouter, index=0),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (Cohere2MoeExperts, Cohere2MoeTopKRouter)):
            for param in module.parameters(recurse=False):
                init.normal_(param, std=self.config.initializer_range)


class Cohere2MoeModel(Cohere2Model, Cohere2MoePreTrainedModel):
    config_class = Cohere2MoeConfig
    decoder_class = Cohere2MoeDecoderLayer
    rotary_class = Cohere2MoeRotaryEmbedding
    output_class = MoeModelOutputWithPast
    make_norm = staticmethod(_norm)


class Cohere2MoeForCausalLM(Cohere2ForCausalLM, Cohere2MoePreTrainedModel):
    config_class = Cohere2MoeConfig
    decoder_model_class = Cohere2MoeModel
    lm_output_class = MoeCausalLMOutputWithPast


__all__ = ["Cohere2MoeForCausalLM", "Cohere2MoeModel", "Cohere2MoePreTrainedModel"]
