# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek decoder with a latent key/value cache and group-limited expert routing."""

import math

import torch
from torch import nn
from ...runtime import initialization as init
from ...runtime import DynamicCache
from ...runtime import use_experts_implementation
from ...runtime import create_causal_mask

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.expert_selection import typed_selection
from gptqmodel_torch.mla import deepseek_v3_topk, expand_mla_key_value
from gptqmodel_torch.mla_config import typed_projection

from ...dbrx_ops import apply_rotary_pos_emb, eager_attention_forward
from ...runtime import (
    ALL_ATTENTION_FUNCTIONS,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..mistral import modeling_mistral as mistral
from .configuration_deepseek_v3 import DeepseekV3Config


def yarn_apply_mscale(rope_parameters, scaling):
    if rope_parameters.get("rope_type") == "yarn":
        factor = rope_parameters.get("factor", 1.0)
        if factor > 1:
            scaling *= (1 + 0.1 * rope_parameters.get("mscale_all_dim", 0) * math.log(factor)) ** 2
    return scaling


def apply_rotary_pos_emb_interleave(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    def even_odd(tensor):
        return tensor.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)

    return apply_rotary_pos_emb(even_odd(q), even_odd(k), cos, sin, unsqueeze_dim)


class DeepseekV3RMSNorm(mistral.MistralRMSNorm):
    pass


class DeepseekV3RotaryEmbedding(mistral.MistralRotaryEmbedding):
    pass


class DeepseekV3Attention(nn.Module):
    norm_class = DeepseekV3RMSNorm
    has_indexer = False

    def __init__(self, config, layer_idx):
        super().__init__()
        self.g_proj = None
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.attention_heads
        self.num_key_value_groups = 1
        projection = typed_projection(config)
        self.qk_nope_head_dim = projection.content_dim
        self.qk_rope_head_dim = projection.rotary_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.kv_lora_rank = projection.key_value_rank
        self.q_lora_rank = projection.query_rank
        self.v_head_dim = projection.value_dim
        self.is_causal = True
        self.scaling = yarn_apply_mscale(config.rope_parameters, self.qk_head_dim**-0.5)
        query_width = self.num_heads * self.qk_head_dim
        if self.q_lora_rank is None:
            self.q = nn.Linear(config.hidden_size, query_width, bias=False)
        else:
            self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=config.attention_bias)
            self.q_a_layernorm = self.norm_class(self.q_lora_rank)
            self.q_b_proj = nn.Linear(self.q_lora_rank, query_width, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=config.attention_bias
        )
        self.kv_a_layernorm = self.norm_class(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False
        )
        self.out = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=config.attention_bias)

    def rotate_queries_keys(self, query, key, position_embeddings):
        rotate = (
            apply_rotary_pos_emb_interleave
            if self.config.rope_interleave
            else apply_rotary_pos_emb
        )
        return rotate(query, key, *position_embeddings)

    def expand_kv(self, kv_nope, k_rot):
        return expand_mla_key_value(
            self.kv_b_proj(kv_nope), k_rot, self.num_heads, self.qk_nope_head_dim, self.v_head_dim
        )

    def _project_attention(self, hidden_states, position_embeddings, cache):
        batch, length, _ = hidden_states.shape
        latent_q = None
        if self.q_lora_rank is None:
            query = self.q(hidden_states)
        else:
            latent_q = self.q_a_layernorm(self.q_a_proj(hidden_states))
            query = self.q_b_proj(latent_q)
        q, qr = (
            query.reshape(batch, length, self.num_heads, -1)
            .transpose(1, 2)
            .split([self.qk_nope_head_dim, self.qk_rope_head_dim], -1)
        )
        kv, kr = self.kv_a_proj_with_mqa(hidden_states).split([self.kv_lora_rank, self.qk_rope_head_dim], -1)
        qr, kr = self.rotate_queries_keys(qr, kr.unsqueeze(1), position_embeddings)
        kv = self.kv_a_layernorm(kv).unsqueeze(1)
        if cache is not None:
            kv, kr = cache.update(kv, kr, self.layer_idx)
        key, value = self.expand_kv(kv, kr)
        return torch.cat((q, qr), -1), key, value, latent_q

    def _attend(self, hidden_states, query, key, value, attention_mask, **kwargs):
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        result, weights = attend(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        if self.g_proj is not None:
            result = result * self.g_proj(hidden_states).sigmoid().unsqueeze(-1)
        return self.out(result.reshape(*hidden_states.shape[:2], -1)), weights

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        query, key, value, latent_q = self._project_attention(hidden_states, position_embeddings, cache)
        if self.has_indexer:
            attention_mask = self.indexed_mask(hidden_states, latent_q, position_embeddings, attention_mask, cache)
        return self._attend(hidden_states, query, key, value, attention_mask, **kwargs)


class DeepseekV3MLP(mistral.MistralMLP):
    def __init__(self, config, intermediate_size=None):
        nn.Module.__init__(self)
        width = config.hidden_size
        inner = intermediate_size or config.intermediate_size
        bias = config.mlp_bias
        self.gate = nn.Linear(width, inner, bias=bias)
        self.up = nn.Linear(width, inner, bias=bias)
        self.down = nn.Linear(inner, width, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]


@use_experts_implementation
class DeepseekV3Experts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        # Fused routed-expert storage keeps the published tensor name that
        # Transformers' expert-fusion transform emits. Modeling reads it through
        # the canonical ``down`` view.
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def down(self):
        """Canonical feed-forward down projection over the fused expert storage."""
        return self.down_proj

    def forward(self, hidden_states, top_k_index, top_k_weights):
        combined = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            slot, token = torch.where(top_k_index.T == expert)
            gate, value = nn.functional.linear(hidden_states[token], self.gate_up_proj[expert]).chunk(2, dim=-1)
            output = nn.functional.linear(self.act_fn(gate) * value, self.down[expert])
            combined.index_add_(0, token, (output * top_k_weights[token, slot, None]).to(combined.dtype))
        return combined


class DeepseekV3TopkRouter(nn.Module):
    inactive_router_score = -torch.inf

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = config.n_routed_experts
        selection = typed_selection(config)
        self.num_group = selection.groups
        self.topk_group = selection.selected_groups
        self.top_k = selection.experts_per_token
        self.norm_topk_prob = selection.normalize_weights
        self.routed_scaling_factor = selection.scale
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.hidden_size, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, hidden_states):
        cfg = self.config
        tokens = hidden_states.reshape(-1, cfg.hidden_size)
        logits = nn.functional.linear(tokens.float(), self.weight.float())
        weights, indices = deepseek_v3_topk(
            logits, self.e_score_correction_bias, *typed_selection(cfg).routing_args(),
            inactive_score=self.inactive_router_score,
        )
        return logits, weights, indices


class DeepseekV3MoE(nn.Module):
    experts_class = DeepseekV3Experts
    router_class = DeepseekV3TopkRouter
    mlp_class = DeepseekV3MLP

    def __init__(self, config):
        super().__init__()
        self.experts = self.experts_class(config)
        self.router = self.router_class(config)
        self.shared_experts = self.mlp_class(config, config.n_shared_experts * config.moe_intermediate_size)

    def forward(self, hidden_states):
        _, weights, indices = self.router(hidden_states)
        routed = self.experts(hidden_states.flatten(0, 1), indices, weights)
        return routed.reshape_as(hidden_states) + self.shared_experts(hidden_states)


class DeepseekV3DecoderLayer(mistral.MistralDecoderLayer):
    attention_class = DeepseekV3Attention
    norm_class = DeepseekV3RMSNorm
    moe_class = DeepseekV3MoE
    mlp_class = DeepseekV3MLP

    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.self_attn = self.attention_class(config, layer_idx)
        sparse = config.mlp_layer_types[layer_idx] != "dense"
        self.mlp = self.moe_class(config) if sparse and config.n_routed_experts else self.mlp_class(config)
        self.input_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)


class DeepseekV3ModelBase(mistral.MistralModelBase):
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "router.weight"]

    config_class = DeepseekV3Config
    _no_split_modules = ["DeepseekV3DecoderLayer"]
    _can_set_experts_implementation_cached_value = True
    _can_record_outputs = {
        "hidden_states": DeepseekV3DecoderLayer,
        "attentions": DeepseekV3Attention,
        "router_logits": OutputRecorder(DeepseekV3TopkRouter, index=0),
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (DeepseekV3Experts, DeepseekV3TopkRouter)):
            for parameter in module.parameters(recurse=False):
                init.normal_(parameter, std=self.config.initializer_range)
            if hasattr(module, "e_score_correction_bias"):
                init.zeros_(module.e_score_correction_bias)


class DeepseekV3Model(DeepseekV3ModelBase, mistral.MistralModel):
    layer_class = DeepseekV3DecoderLayer
    rotary_class = DeepseekV3RotaryEmbedding
    norm_class = DeepseekV3RMSNorm

    def _forward_layers(self, hidden_states, **layer_kwargs):
        for layer in self.layers:
            hidden_states = layer(hidden_states, **layer_kwargs)
        return hidden_states

    @staticmethod
    def prepare_attention_mask(config, states, mask, cache, position_ids, *, cu_seq_lens_q=None):
        return create_causal_mask(config, states, mask, cache, position_ids)

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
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
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.shape[1], device=x.device) + offset).unsqueeze(0)
        mask_options = {}
        if (boundaries := kwargs.get("cu_seq_lens_q")) is not None:
            mask_options["cu_seq_lens_q"] = boundaries
        mask = self.prepare_attention_mask(self.config, x, attention_mask, cache, position_ids, **mask_options)
        rotary = self.rotary_emb(x, position_ids)
        x = self._forward_layers(
            x, attention_mask=mask, cache=cache, position_ids=position_ids,
            position_embeddings=rotary, use_cache=use_cache, **kwargs,
        )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class DeepseekV3ForCausalLM(DeepseekV3ModelBase, mistral.MistralForCausalLM):
    decoder_class = DeepseekV3Model

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs)
        )
        return MoeCausalLMOutputWithPast(
            logits=logits,
            loss=loss,
            cache=output.cache,
            router_logits=output.router_logits,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )
