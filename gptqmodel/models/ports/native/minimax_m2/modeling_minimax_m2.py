# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M2 decoder with normalized queries and keys and sigmoid expert routing."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    DynamicCache,
    MoeModelOutputWithPast,
    OutputRecorder,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
)
from ..llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding, apply_rotary_pos_emb, eager_attn_forward
from ..mixtral.modeling_mixtral import (
    MixtralDecoderLayer,
    MixtralExperts,
    MixtralForCausalLM,
    MixtralModel,
    MixtralModelBase,
    MixtralTopKRouter,
)
from .configuration_minimax_m2 import MiniMaxM2Config


class MiniMaxM2RotaryEmbedding(LlamaRotaryEmbedding):
    pass


class MiniMaxM2TopKRouter(MixtralTopKRouter):
    def forward(self, hidden_states, e_score_correction_bias):
        logits = F.linear(hidden_states.reshape(-1, self.weight.size(1)).float(), self.weight.float())
        scores = logits.sigmoid()
        indices = (scores + e_score_correction_bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return logits, (weights / weights.sum(-1, keepdim=True)).to(hidden_states.dtype), indices


class MiniMaxM2SparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.register_buffer("e_score_correction_bias", torch.zeros(config.local_experts))
        self.router = MiniMaxM2TopKRouter(config)
        self.experts = MixtralExperts(config)
        self.jitter_noise = config.router_jitter_noise

    def forward(self, hidden_states):
        if self.training and self.jitter_noise:
            hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(
                1 - self.jitter_noise, 1 + self.jitter_noise
            )
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        _, weights, experts = self.router(flat, self.e_score_correction_bias)
        return self.experts(flat, experts, weights).view_as(hidden_states)


class MiniMaxM2Attn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        q_width = config.attn_heads * self.head_dim
        kv_width = config.kv_heads * self.head_dim
        self.q = nn.Linear(config.hidden_size, q_width, bias=False)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.out = nn.Linear(q_width, config.hidden_size, bias=False)
        self.q_norm = LlamaRMSNorm(q_width, config.rms_norm_eps)
        self.k_norm = LlamaRMSNorm(kv_width, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        def heads(x):
            return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q = heads(self.q_norm(self.q(hidden_states)))
        k = heads(self.k_norm(self.k(hidden_states)))
        v = heads(self.v(hidden_states))
        width = position_embeddings[0].size(-1)
        qr, kr = apply_rotary_pos_emb(q[..., :width], k[..., :width], *position_embeddings)
        q = torch.cat((qr, q[..., width:]), -1)
        k = torch.cat((kr, k[..., width:]), -1)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        result, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(result.flatten(2)), weights


class MiniMaxM2DecoderLayer(MixtralDecoderLayer):
    attn_class = MiniMaxM2Attn
    mlp_class = MiniMaxM2SparseMoeBlock


class MiniMaxM2ModelBase(MixtralModelBase):
    config_class = MiniMaxM2Config
    no_split_modules = ["MiniMaxM2DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": MiniMaxM2DecoderLayer,
        "attentions": MiniMaxM2Attn,
        "router_logits": OutputRecorder(MiniMaxM2TopKRouter, index=0),
    }


class MiniMaxM2Model(MiniMaxM2ModelBase, MixtralModel):
    layer_class = MiniMaxM2DecoderLayer
    rotary_class = MiniMaxM2RotaryEmbedding

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply token IDs or embeddings")
        states = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if cache is None and use_cache:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            seen = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(seen, seen + states.size(1), device=states.device)[None]
        angles = self.rotary_emb(states, position_ids)
        mask = create_causal_mask(self.config, states, attention_mask, cache, position_ids)
        for layer in self.layers:
            states = layer(
                states,
                attention_mask=mask,
                position_ids=position_ids,
                cache=cache,
                position_embeddings=angles,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(states), cache=cache)


class MiniMaxM2ForCausalLM(MiniMaxM2ModelBase, MixtralForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = MiniMaxM2Model
    forward = MixtralForCausalLM.forward


__all__ = ["MiniMaxM2Model", "MiniMaxM2ModelBase", "MiniMaxM2ForCausalLM"]
