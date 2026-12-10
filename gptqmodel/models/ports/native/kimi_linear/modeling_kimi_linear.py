# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi Linear decoder using multi-latent attention and the Kimi delta rule."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import initialization as init
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.nn import rms_norm

from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3Experts,
    DeepseekV3MLP,
    DeepseekV3PreTrainedModel,
    DeepseekV3TopkRouter,
)
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3RMSNorm as KimiLinearRMSNorm,
)
from ..glm5_next.modeling_glm5_next import chunked_delta
from ..llama.modeling_llama import eager_attention_forward
from ..mixtral.modeling_mixtral import MixtralForCausalLM
from .configuration_kimi_linear import KimiLinearConfig


def apply_mask_to_padding_states(hidden_states, attention_mask):
    if attention_mask is not None and attention_mask.size(0) > 1 and attention_mask.size(1) > 1:
        hidden_states = hidden_states * attention_mask[:, -hidden_states.size(1) :, None].to(hidden_states)
    return hidden_states


class KimiLinearRMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, activation="sigmoid"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = activation

    def forward(self, hidden_states, gate=None):
        state = rms_norm(hidden_states.float(), self.variance_epsilon) * self.weight.float()
        if gate is not None:
            state = state * gate.float().sigmoid()
        return state.to(hidden_states.dtype)


class KimiLinearAttention(DeepseekV3Attention):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.config, self.layer_idx = config, layer_idx
        self.num_heads = config.num_attention_heads
        self.num_key_value_groups = 1
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.q_lora_rank, self.kv_lora_rank = config.q_lora_rank, config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.is_causal = True
        self.scaling = self.qk_head_dim**-0.5
        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
        else:
            self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=config.attention_bias)
            self.q_a_layernorm = KimiLinearRMSNorm(self.q_lora_rank)
            self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=config.attention_bias
        )
        self.kv_a_layernorm = KimiLinearRMSNorm(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=config.attention_bias)

    def rotate_queries_keys(self, query, key, position_embeddings):
        return query, key


class KimiLinearForgetGate(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.linear_head_dim
        width = config.linear_num_heads * dim
        self.f_a_proj = nn.Linear(config.hidden_size, dim, bias=False)
        self.f_b_proj = nn.Linear(dim, width, bias=False)
        self.dt_bias = nn.Parameter(torch.empty(width))
        self.A_log = nn.Parameter(torch.empty(1, 1, config.linear_num_heads, 1))

    def forward(self, hidden_states):
        projected = self.f_b_proj(self.f_a_proj(hidden_states))
        z = projected.float() + self.dt_bias.float()
        return -self.A_log.float().exp() * (1 + z.exp()).log().unflatten(-1, (self.A_log.size(2), -1))


def _delta_rule(q, k, v, log_decay, beta, initial):
    if initial is None or q.size(1) != 1:
        return chunked_delta(q, k, v, log_decay, beta, initial)
    q = q.float() / (q.float().square().sum(-1, keepdim=True) + 1e-6).sqrt() * q.size(-1) ** -0.5
    k = k.float() / (k.float().square().sum(-1, keepdim=True) + 1e-6).sqrt()
    state = initial if initial is not None else k.new_zeros(k.size(0), k.size(2), k.size(3), v.size(3))
    outputs = []
    for i in range(q.size(1)):
        key = k[:, i]
        state = state * log_decay[:, i].exp().unsqueeze(-1)
        predicted = (key.unsqueeze(-1) * state).sum(-2)
        update = (v[:, i].float() - predicted) * beta[:, i, :, None]
        state = state + key.unsqueeze(-1) * update.unsqueeze(-2)
        outputs.append((q[:, i].unsqueeze(-1) * state).sum(-2))
    return torch.stack(outputs, 1).to(v.dtype), state


class KimiLinearDeltaAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = dim = config.linear_head_dim
        self.num_heads = config.linear_num_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        width = self.num_heads * dim
        self.q_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.conv1d = nn.Conv1d(
            3 * width,
            3 * width,
            self.conv_kernel_size,
            padding=self.conv_kernel_size - 1,
            groups=3 * width,
            bias=False,
        )
        self.forget_gate = KimiLinearForgetGate(config)
        self.b_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.g_a_proj = nn.Linear(config.hidden_size, dim, bias=False)
        self.g_b_proj = nn.Linear(dim, width, bias=False)
        self.o_norm = KimiLinearRMSNormGated(dim, config.rms_norm_eps)
        self.o_proj = nn.Linear(width, config.hidden_size, bias=False)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        state = apply_mask_to_padding_states(hidden_states, attention_mask)
        packed = torch.cat([p(state) for p in (self.q_proj, self.k_proj, self.v_proj)], -1).transpose(1, 2)
        length = packed.size(-1)
        previous = cache is not None and cache.has_previous_state(self.layer_idx)
        memory = cache.get_recurrent_state(self.layer_idx) if previous else None
        if cache is not None:
            packed = cache.update_conv_state(packed, self.layer_idx, conv_kernel_size=self.conv_kernel_size)
        if previous and length == 1:
            mixed = F.conv1d(packed, self.conv1d.weight, groups=self.conv1d.groups)
        else:
            mixed = self.conv1d(packed)[..., : packed.size(-1)]
        q, k, v = [
            t.unflatten(-1, (self.num_heads, self.head_dim))
            for t in F.silu(mixed[..., -length:]).transpose(1, 2).chunk(3, -1)
        ]
        values, memory = _delta_rule(q, k, v, self.forget_gate(state), self.b_proj(state).sigmoid(), memory)
        if cache is not None:
            cache.update_recurrent_state(memory, self.layer_idx)
        gate = self.g_b_proj(self.g_a_proj(state)).view_as(values)
        return self.o_proj(self.o_norm(values, gate).flatten(2))


class KimiLinearTopkRouter(DeepseekV3TopkRouter):
    def forward(self, hidden_states):
        cfg = self.config
        logits = F.linear(hidden_states.reshape(-1, cfg.hidden_size).float(), self.weight.float())
        scores = logits.sigmoid()
        grouped = (scores + self.e_score_correction_bias).reshape(logits.size(0), cfg.num_expert_group, -1)
        rank = grouped.topk(2, -1).values.sum(-1)
        keep = torch.zeros_like(rank, dtype=torch.bool).scatter_(
            1, rank.topk(cfg.topk_group, sorted=False).indices, True
        )
        ids = (
            grouped.masked_fill(~keep.unsqueeze(-1), 0)
            .reshape_as(scores)
            .topk(cfg.num_experts_per_token, sorted=False)
            .indices
        )
        weights = scores.gather(-1, ids)
        if cfg.moe_renormalize:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return logits, weights * cfg.routed_scaling_factor, ids


class KimiLinearMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = DeepseekV3Experts(config)
        self.gate = KimiLinearTopkRouter(config)
        self.shared_experts = DeepseekV3MLP(config, config.moe_intermediate_size * config.num_shared_experts)

    def forward(self, state):
        _, weights, indices = self.gate(state)
        return self.experts(state.flatten(0, 1), indices, weights).view_as(state) + self.shared_experts(state)


class KimiLinearDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, idx):
        super().__init__()
        self.linear = config.layer_types[idx] == "linear_attention"
        self.self_attn = (KimiLinearDeltaAttention if self.linear else KimiLinearAttention)(config, idx)
        self.mlp = (DeepseekV3MLP if config.mlp_layer_types[idx] == "dense" else KimiLinearMoE)(config)
        self.input_layernorm = KimiLinearRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = KimiLinearRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        attended = self.self_attn(
            self.input_layernorm(hidden_states), attention_mask=attention_mask, cache=cache, **kwargs
        )
        state = hidden_states + (attended if self.linear else attended[0])
        return state + self.mlp(self.post_attention_layernorm(state))


class KimiLinearPreTrainedModel(DeepseekV3PreTrainedModel):
    config_class = KimiLinearConfig
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "gate.weight", "dt_bias"]

    @classmethod
    def _can_set_attn_implementation(cls):
        return True

    _can_record_outputs = {
        "hidden_states": KimiLinearDecoderLayer,
        "attentions": KimiLinearAttention,
        "router_logits": OutputRecorder(KimiLinearTopkRouter, index=0),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, KimiLinearForgetGate):
            with torch.no_grad():
                init.copy_(module.A_log, torch.empty_like(module.A_log).uniform_(1, 16).log_())
                dt = torch.exp(torch.empty_like(module.dt_bias).uniform_(math.log(0.001), math.log(0.1)))
                init.copy_(module.dt_bias, dt + torch.log(-torch.expm1(-dt)))


class KimiLinearModel(KimiLinearPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(KimiLinearDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = KimiLinearRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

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
            raise ValueError("Supply tokens or embeddings")
        state = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if cache is None and use_cache:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            seen = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(seen, seen + state.size(1), device=state.device)[None]
        causal = create_causal_mask(self.config, state, attention_mask, cache, position_ids)
        for layer in self.layers:
            state = layer(
                state,
                attention_mask=attention_mask if layer.linear else causal,
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(state), cache=cache)


class KimiLinearForCausalLM(KimiLinearPreTrainedModel, MixtralForCausalLM):
    decoder_class = KimiLinearModel


__all__ = ["KimiLinearPreTrainedModel", "KimiLinearModel", "KimiLinearForCausalLM"]
