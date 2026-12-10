# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Afmoe checkpoint decoder implemented for GPT-QModel."""

import torch
from torch import nn
from transformers import initialization as init
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_masks_for_generate,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..mistral import modeling_mistral as mistral
from ..qwen3 import modeling_qwen3 as qwen
from .configuration_afmoe import AfmoeConfig


class AfmoeRMSNorm(mistral.MistralRMSNorm):
    pass


class AfmoeRotaryEmbedding(mla.DeepseekV3RotaryEmbedding):
    pass


class AfmoeMLP(mla.DeepseekV3MLP):
    pass


class AfmoeExperts(mla.DeepseekV3Experts):
    pass


class AfmoeAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.layer_type = config.layer_types[layer_idx]
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.is_causal = True
        query_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)

        self.q_norm = AfmoeRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = AfmoeRMSNorm(self.head_dim, config.rms_norm_eps)

        self.gate_proj = nn.Linear(config.hidden_size, query_width, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).reshape(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).reshape(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(shape).transpose(1, 2)
        if isinstance(attention_mask, dict):
            attention_mask = attention_mask[self.layer_type]
        if self.layer_type == "sliding_attention":
            q, k = qwen.apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, qwen.eager_attention_forward
        )
        context, weights = attention(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(context.reshape(batch, length, -1) * self.gate_proj(hidden_states).sigmoid()), weights


class AfmoeTokenChoiceRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

    def forward(self, hidden_states, expert_bias):
        logits = self.gate(hidden_states.flatten(0, 1))
        probs = logits.float().sigmoid()
        ids = (probs + expert_bias).topk(self.top_k).indices
        weights = probs.gather(-1, ids)
        return logits, weights / (weights.sum(-1, keepdim=True) + 1e-20) * self.route_scale, ids


class AfmoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.expert_bias = nn.Parameter(torch.zeros(config.num_experts), requires_grad=False)
        self.router = AfmoeTokenChoiceRouter(config)
        self.shared_experts = AfmoeMLP(config, config.num_shared_experts * config.moe_intermediate_size)
        self.experts = AfmoeExperts(config)

    def forward(self, hidden_states):
        _, weights, ids = self.router(hidden_states, self.expert_bias)
        routed = self.experts(hidden_states.flatten(0, 1), ids, weights)
        return routed.reshape_as(hidden_states) + self.shared_experts(hidden_states)


class AfmoeDecoderLayer(mistral.GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.self_attn = AfmoeAttention(config, index)
        self.input_layernorm = AfmoeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = AfmoeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.pre_mlp_layernorm = AfmoeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_mlp_layernorm = AfmoeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = AfmoeMLP(config) if index < config.num_dense_layers else AfmoeSparseMoeBlock(config)

    def forward(
        self, hidden_states, attention_mask=None, position_ids=None, cache=None, position_embeddings=None, **kwargs
    ):
        update, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, attention_mask, cache=cache, **kwargs
        )
        x = hidden_states + self.post_attention_layernorm(update)
        return x + self.post_mlp_layernorm(self.mlp(self.pre_mlp_layernorm(x)))


class AfmoePreTrainedModel(mla.DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["expert_bias"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, AfmoeTokenChoiceRouter):
            init.zeros_(module.gate.weight)
        if isinstance(module, AfmoeSparseMoeBlock):
            init.zeros_(module.expert_bias)

    config_class = AfmoeConfig
    _no_split_modules = ["AfmoeDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": AfmoeDecoderLayer,
        "attentions": AfmoeAttention,
        "router_logits": OutputRecorder(AfmoeTokenChoiceRouter, index=0),
    }


class AfmoeModel(AfmoePreTrainedModel, mla.DeepseekV3Model):
    layer_class = AfmoeDecoderLayer
    rotary_class = AfmoeRotaryEmbedding
    norm_class = AfmoeRMSNorm

    @staticmethod
    def prepare_attention_mask(config, states, mask, cache, position_ids):
        return create_masks_for_generate(config, states, mask, cache, position_ids=position_ids)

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
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if self.config.mup_enabled:
            x = x * self.config.hidden_size**0.5
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.shape[1], device=x.device) + offset).unsqueeze(0)
        make_mask = self.prepare_attention_mask
        mask = make_mask(self.config, x, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(
                x,
                attention_mask=mask,
                cache=cache,
                position_ids=position_ids,
                position_embeddings=rotary,
                use_cache=use_cache,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class AfmoeForCausalLM(AfmoePreTrainedModel, mla.DeepseekV3ForCausalLM):
    decoder_class = AfmoeModel

    def __init__(self, config):
        # Upstream transformers.AfmoeConfig omits fields that the vendored
        # DeepSeek MLP/expert stack reads directly. Normalize them here so the
        # modeling code can keep reading normalized attributes.
        fields = vars(config)
        if "mlp_bias" not in fields:
            config.mlp_bias = False
        if "n_routed_experts" not in fields:
            config.n_routed_experts = config.num_experts
        super().__init__(config)
