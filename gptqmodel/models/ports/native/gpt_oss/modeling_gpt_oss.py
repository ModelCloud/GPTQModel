# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-OSS with learned attention sinks and interleaved, biased SwiGLU experts."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.nn import rms_norm_with_float32_gain, topk_softmax
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    DynamicCache,
    MoeModelOutputWithPast,
    OutputRecorder,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
    use_experts_implementation,
)
from ...runtime import initialization as init
from ..llama.modeling_llama import LlamaAttn, LlamaRotaryEmbedding, repeat_kv
from ..mixtral import modeling_mixtral as mixtral
from .configuration_gpt_oss import GptOssConfig


load_balancing_loss_func = mixtral.load_balancing_loss_func


class GptOssRMSNorm(mixtral.MixtralRMSNorm):
    def forward(self, hidden_states):
        # GPT-OSS keeps norm weights in fp32 while activations may be fp16;
        # restore the activation dtype like the framework RMSNorm does.
        return rms_norm_with_float32_gain(hidden_states, self.weight, self.variance_epsilon)


@use_experts_implementation(is_transposed=True, is_concatenated=False, has_bias=True)
class GptOssExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = h = config.hidden_size
        self.intermediate_size = d = config.intermediate_size
        self.num_experts = n = config.local_experts
        self.alpha = config.swiglu_alpha
        self.limit = config.swiglu_limit
        self.gate_up_proj = nn.Parameter(torch.empty(n, h, 2 * d))
        self.gate_up_proj_bias = nn.Parameter(torch.zeros(n, 2 * d))
        self.down = nn.Parameter(torch.empty(n, d, h))
        self.down_proj_bias = nn.Parameter(torch.zeros(n, h))

    def _apply_gate(self, gate_up):
        gate = gate_up[..., ::2].clamp(max=self.limit)
        up = gate_up[..., 1::2].clamp(-self.limit, self.limit)
        return (gate * (self.alpha * gate).sigmoid()) * (up + 1)

    @property
    def down_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``down_proj``."""
        return self.down

    def forward(self, hidden_states, router_indices=None, routing_weights=None):
        tokens = hidden_states.reshape(-1, self.hidden_size)
        output = torch.zeros_like(tokens)
        for i in range(self.num_experts):
            slot, row = torch.where(router_indices.T == i)
            if row.numel():
                intermediate = tokens[row] @ self.gate_up_proj[i] + self.gate_up_proj_bias[i]
                update = self._apply_gate(intermediate) @ self.down[i] + self.down_proj_bias[i]
                output.index_add_(0, row, (update * routing_weights[row, slot, None]).to(output.dtype))
        return output.reshape_as(hidden_states)


class GptOssTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.experts_per_token
        self.num_experts = config.local_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))
        self.bias = nn.Parameter(torch.zeros(self.num_experts))

    def forward(self, hidden_states):
        logits = F.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight, self.bias)
        weights, ids = topk_softmax(logits, self.top_k, stable=False)
        return logits, weights, ids


class GptOssMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = GptOssTopKRouter(config)
        self.experts = GptOssExperts(config)

    def forward(self, hidden_states):
        _, weights, ids = self.router(hidden_states)
        values = self.experts(hidden_states.reshape(-1, hidden_states.size(-1)), ids, weights)
        return values.reshape_as(hidden_states), weights


class GptOssRotaryEmbedding(LlamaRotaryEmbedding):
    def forward(self, x, position_ids):
        cos, sin = super().forward(x, position_ids)
        return cos.chunk(2, -1)[0], sin.chunk(2, -1)[0]


def _apply_rotary_emb(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


def eager_attn_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    groups = module.kv_groups
    scores = (query @ repeat_kv(key, groups).transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    sinks = module.sinks.view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
    joined = torch.cat([scores, sinks], dim=-1)
    weights = (joined - joined.amax(-1, True)).softmax(dim=-1, dtype=torch.float32)[..., :-1].to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=module.training)
    return (weights @ repeat_kv(value, groups)).transpose(1, 2).contiguous(), weights


class GptOssAttn(LlamaAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.layer_type = config.layer_types[layer_idx]
        self.sliding_window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.sinks = nn.Parameter(torch.empty(config.attn_heads))

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q, k, v = [p(hidden_states).reshape(shape).transpose(1, 2) for p in (self.q, self.k, self.v)]
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        out, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            sliding_window=self.sliding_window,
            s_aux=self.sinks,
            **kwargs,
        )
        return self.out(out.flatten(2)), weights


class GptOssDecoderLayer(mixtral.MixtralDecoderLayer):
    attn_class = GptOssAttn
    norm_class = GptOssRMSNorm
    mlp_class = GptOssMLP

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        update, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, attention_mask, cache, **kwargs
        )
        x = hidden_states + update
        update, _ = self.mlp(self.post_attn_layernorm(x))
        return x + update


class GptOssModelBase(mixtral.MixtralModelBase):
    supports_experts = True

    config_class = GptOssConfig
    fp32_patterns = ["input_layernorm", "post_attn_layernorm", "norm"]
    no_split_modules = ["GptOssDecoderLayer"]
    attn_features = mixtral.MixtralModelBase.attn_features - {FEATURE.ATTN_SDPA}
    _can_record_outputs = {
        "router_logits": OutputRecorder(GptOssTopKRouter, index=0),
        "hidden_states": GptOssDecoderLayer,
        "attentions": GptOssAttn,
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GptOssTopKRouter):
            init.normal_(module.weight, std=self.config.initializer_range)
            init.normal_(module.bias, std=self.config.initializer_range)
        if isinstance(module, GptOssExperts):
            init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            init.normal_(module.down, std=self.config.initializer_range)
            init.zeros_(module.gate_up_proj_bias)
            init.zeros_(module.down_proj_bias)
        if isinstance(module, GptOssAttn):
            init.normal_(module.sinks, std=self.config.initializer_range)


class GptOssModel(GptOssModelBase, mixtral.MixtralModel):
    layer_class = GptOssDecoderLayer
    norm_class = GptOssRMSNorm
    rotary_class = GptOssRotaryEmbedding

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
            raise ValueError("Supply exactly one text representation")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + start)[None, :]
        make = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
        masks = (
            attention_mask
            if isinstance(attention_mask, dict)
            else {
                k: make[k](self.config, x, attention_mask, cache, position_ids) for k in set(self.config.layer_types)
            }
        )
        rotary = self.rotary_emb(x, position_ids)
        for kind, layer in zip(self.config.layer_types, self.layers):
            x = layer(
                x,
                attention_mask=masks[kind],
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=rotary,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class GptOssForCausalLM(GptOssModelBase, mixtral.MixtralForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = GptOssModel
    forward = mixtral.MixtralForCausalLM.forward


class GptOssForSequenceClassification(GptOssModelBase, mixtral.MixtralForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    decoder_class = GptOssModel


class GptOssForTokenClassification(GptOssModelBase, mixtral.MixtralForTokenClassification):
    objective = Objective.TOKEN_CLASSIFICATION
    decoder_class = GptOssModel


__all__ = [
    "GptOssForCausalLM",
    "GptOssForSequenceClassification",
    "GptOssForTokenClassification",
    "GptOssModel",
    "GptOssModelBase",
]
