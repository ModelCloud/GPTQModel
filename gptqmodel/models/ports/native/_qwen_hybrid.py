# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Alternating gated delta and softmax decoder blocks for Qwen hybrid models."""

import torch
from torch import nn

from gptqmodel.utils.leapquant import make_leapquant_cache, validate_leapquant_inputs
from gptqmodel_torch.nn import apply_rotary_prefix

from ..residual_paths import lpcd_gqa, lpcd_residual_paths, sequential_residual_paths
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    GradientCheckpointingLayer,
    capture_outputs,
    create_causal_mask,
    create_recurrent_attention_mask,
    deprecate_kwarg,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ._qwen_delta import GatedDeltaNet, OffsetRMSNorm
from .qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, eager_attention_forward
from .qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from .qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts, Qwen3MoeModelBase, Qwen3MoeTopKRouter
from .qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding


def partial_rope_parameters(config, **kwargs):
    width = int(config.head_dim * config.rope_parameters.get("partial_rotary_factor", 1.))
    exponent = torch.arange(0, width, 2, dtype=torch.float32, device=kwargs.get("device")) / width
    return 1 / config.rope_parameters["rope_theta"] ** exponent, 1.


class HybridRotaryEmbedding(Qwen2RotaryEmbedding):
    compute_default_rope_parameters = staticmethod(partial_rope_parameters)


class HybridMultimodalRotaryEmbedding(Qwen3VLTextRotaryEmbedding):
    compute_default_rope_parameters = staticmethod(partial_rope_parameters)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return apply_rotary_prefix(q, cos, sin), apply_rotary_prefix(k, cos, sin)


class HybridAttention(nn.Module):
    norm_class = OffsetRMSNorm

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        query = config.attention_heads * self.head_dim
        kv = config.key_value_heads * self.head_dim
        self.q = nn.Linear(config.hidden_size, 2 * query, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, kv, bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, kv, bias=config.attention_bias)
        self.out = nn.Linear(query, config.hidden_size, bias=config.attention_bias)
        self.q_norm = self.norm_class(self.head_dim, config.rms_norm_eps)
        self.k_norm = self.norm_class(self.head_dim, config.rms_norm_eps)

    @lpcd_gqa(gated_query=True)
    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if cache is None:
            cache = kwargs.pop("past_key_values", None)
        batch, length = hidden_states.shape[:2]
        shape = (batch, length, -1, self.head_dim)
        q, gate = self.q(hidden_states).view(batch, length, -1, 2 * self.head_dim).chunk(2, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states).view(shape)).transpose(1, 2)
        v = self.v(hidden_states).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        x, weights = attention(self, q, k, v, attention_mask, scaling=self.scaling,
                               dropout=self.attention_dropout if self.training else 0., **kwargs)
        return self.out(x.reshape(batch, length, -1) * gate.reshape(batch, length, -1).sigmoid()), weights


class HybridMoE(nn.Module):
    router_class = Qwen3MoeTopKRouter
    experts_class = Qwen3MoeExperts
    mlp_class = Qwen2MoeMLP

    def __init__(self, config):
        super().__init__()
        self.router = self.router_class(config)
        self.experts = self.experts_class(config)
        self.shared_expert = self.mlp_class(config, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))
        _, weights, ids = self.router(flat)
        routed = self.experts(flat, ids, weights)
        shared = self.shared_expert(flat) * self.shared_expert_gate(flat).sigmoid()
        return (routed + shared).reshape_as(x)


class HybridDecoderLayer(GradientCheckpointingLayer):
    mlp_class = Qwen2MoeMLP
    moe_class = HybridMoE
    delta_class = GatedDeltaNet
    attn_class = HybridAttention
    norm_class = OffsetRMSNorm

    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = self.delta_class(config, layer_idx)
        else:
            self.self_attn = self.attn_class(config, layer_idx)
        sparse = (config.experts > 0 and layer_idx not in config.mlp_only_layers
                  and (layer_idx + 1) % config.decoder_sparse_step == 0)
        self.mlp = self.moe_class(config) if sparse else self.mlp_class(config)
        self.input_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)

    def residual_paths(self):
        projection = (
            f"linear_attn.{self.linear_attn.out_name}"
            if self.block_type == "linear_attention" else "self_attn.out"
        )
        return sequential_residual_paths(self, attention_projection=projection)

    @lpcd_residual_paths(residual_paths)
    def forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None, cache=None, **kwargs):
        if cache is None:
            cache = kwargs.pop("past_key_values", None)
        x = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            update = self.linear_attn(x, cache=cache, attention_mask=attention_mask, **kwargs)
        else:
            update, _ = self.self_attn(x, position_embeddings, attention_mask, cache, **kwargs)
        hidden_states = hidden_states + update
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class HybridModelBase(Qwen3MoeModelBase):
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, OffsetRMSNorm):
            init.zeros_(module.weight)
        if isinstance(module, GatedDeltaNet):
            init.ones_(module.dt_bias)
            init.copy_(module.A_log, module.sample_log_decay(module.A_log))

    @classmethod
    def _can_set_experts_implementation(cls):
        return True


class HybridTextModel(HybridModelBase):
    layer_class = HybridDecoderLayer
    rotary_class = HybridMultimodalRotaryEmbedding
    output_class = BaseModelOutputWithPast
    norm_class = OffsetRMSNorm
    multimodal = True

    def __init__(self, config):
        super().__init__(config)
        self.supports_state_quant = "linear_attention" in config.layer_types
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(self.layer_class(config, i) for i in range(config.layers_hidden))
        self.norm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = self.rotary_class(config)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds.")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        state_quant = getattr(self, "_gptqmodel_state_quant", None)
        if use_cache and cache is None:
            cache = make_leapquant_cache(self.config, state_quant)
        if state_quant is not None or getattr(cache, "state_quant", None) is not None:
            validate_leapquant_inputs(attention_mask, kwargs)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(x.size(1), device=x.device)[None, :] + offset
        text_positions = position_ids if position_ids.ndim == 2 else position_ids[0] if position_ids.size(0)==4 else None
        spatial_positions = position_ids if position_ids.ndim == 2 else position_ids[-3:]
        if self.multimodal and spatial_positions.ndim == 2:
            spatial_positions = spatial_positions.unsqueeze(0).expand(3, -1, -1)
        rotary = self.rotary_emb(x, spatial_positions)
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            masks = {
                "full_attention": create_causal_mask(self.config, x, attention_mask, cache, position_ids=text_positions),
                "linear_attention": create_recurrent_attention_mask(self.config, x, attention_mask, cache),
            }
        for layer in self.layers:
            x = layer(x, position_embeddings=rotary, attention_mask=masks[layer.block_type],
                      position_ids=text_positions, cache=cache, **kwargs)
        return self.output_class(last_hidden_state=self.norm(x), cache=cache)
