# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M2 decoder with normalized queries and keys and sigmoid expert routing."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding, apply_rotary_pos_emb, eager_attention_forward
from ..mixtral.modeling_mixtral import (
    MixtralDecoderLayer,
    MixtralExperts,
    MixtralForCausalLM,
    MixtralModel,
    MixtralPreTrainedModel,
    MixtralTopKRouter,
)
from .configuration_minimax_m2 import MiniMaxM2Config


class MiniMaxM2RotaryEmbedding(LlamaRotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        width = int(config.head_dim * config.rope_parameters.get("partial_rotary_factor", 1.0))
        exponent = torch.arange(0, width, 2, device=kwargs.get("device")).float() / width
        return 1 / (config.rope_parameters["rope_theta"] ** exponent), 1.0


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
        self.register_buffer("e_score_correction_bias", torch.zeros(config.num_local_experts))
        self.gate = MiniMaxM2TopKRouter(config)
        self.experts = MixtralExperts(config)
        self.jitter_noise = config.router_jitter_noise

    def forward(self, hidden_states):
        if self.training and self.jitter_noise:
            hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(
                1 - self.jitter_noise, 1 + self.jitter_noise
            )
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        _, weights, experts = self.gate(flat, self.e_score_correction_bias)
        return self.experts(flat, experts, weights).view_as(hidden_states)


class MiniMaxM2Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        q_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, q_width, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.o_proj = nn.Linear(q_width, config.hidden_size, bias=False)
        self.q_norm = LlamaRMSNorm(q_width, config.rms_norm_eps)
        self.k_norm = LlamaRMSNorm(kv_width, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        def heads(x):
            return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q = heads(self.q_norm(self.q_proj(hidden_states)))
        k = heads(self.k_norm(self.k_proj(hidden_states)))
        v = heads(self.v_proj(hidden_states))
        width = position_embeddings[0].size(-1)
        qr, kr = apply_rotary_pos_emb(q[..., :width], k[..., :width], *position_embeddings)
        q = torch.cat((qr, q[..., width:]), -1)
        k = torch.cat((kr, k[..., width:]), -1)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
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
        return self.o_proj(result.flatten(2)), weights


class MiniMaxM2DecoderLayer(MixtralDecoderLayer):
    attention_class = MiniMaxM2Attention
    mlp_class = MiniMaxM2SparseMoeBlock


class MiniMaxM2PreTrainedModel(MixtralPreTrainedModel):
    config_class = MiniMaxM2Config
    _no_split_modules = ["MiniMaxM2DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": MiniMaxM2DecoderLayer,
        "attentions": MiniMaxM2Attention,
        "router_logits": OutputRecorder(MiniMaxM2TopKRouter, index=0),
    }


class MiniMaxM2Model(MiniMaxM2PreTrainedModel, MixtralModel):
    layer_class = MiniMaxM2DecoderLayer
    rotary_class = MiniMaxM2RotaryEmbedding

    @deprecate_kwarg("past_key_values", "5.40", new_name="cache")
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
        states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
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


class MiniMaxM2ForCausalLM(MiniMaxM2PreTrainedModel, MixtralForCausalLM):
    decoder_class = MiniMaxM2Model
    forward = deprecate_kwarg("past_key_values", "5.40", new_name="cache")(MixtralForCausalLM.forward)


__all__ = ["MiniMaxM2Model", "MiniMaxM2PreTrainedModel", "MiniMaxM2ForCausalLM"]
