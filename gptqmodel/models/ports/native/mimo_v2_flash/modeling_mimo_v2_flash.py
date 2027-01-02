# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiMo-V2-Flash mixed-window decoder and routed feed-forward layers."""

import torch
from torch import nn

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...rotary import PatternRotaryEmbedding
from ...runtime import (
    DynamicCache,
    MoeModelOutputWithPast,
    OutputRecorder,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
)
from ...runtime import (
    initialization as init,
)
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3DecoderLayer,
    DeepseekV3Experts,
    DeepseekV3MLP,
    DeepseekV3ModelBase,
    DeepseekV3RMSNorm,
    DeepseekV3TopkRouter,
)
from ..llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
from ..mixtral.modeling_mixtral import MixtralForCausalLM, MixtralModel
from .configuration_mimo_v2_flash import MiMoV2FlashConfig


class MiMoV2FlashRotaryEmbedding(PatternRotaryEmbedding):
    def __init__(self, config):
        super().__init__(config, layer_types=list(dict.fromkeys(config.layer_types)))

    def frequencies(self, kind, device=None):
        spec = self.config.rope_parameters[kind]
        dim = int(self.config.head_dim * spec["partial_rotary_factor"])
        powers = torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim
        return 1 / (spec["rope_theta"] ** powers)

    def compute_frequencies(self, kind, device=None):
        return self.frequencies(kind, device), 1.0


class MiMoV2FlashMLP(DeepseekV3MLP):
    pass


class MiMoV2FlashRMSNorm(DeepseekV3RMSNorm):
    pass


class MiMoV2FlashExperts(DeepseekV3Experts):
    pass


class MiMoV2FlashTopkRouter(DeepseekV3TopkRouter):
    pass


class MiMoV2FlashMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = MiMoV2FlashExperts(config)
        self.router = MiMoV2FlashTopkRouter(config)

    def forward(self, hidden_states):
        _, weights, indices = self.router(hidden_states)
        return self.experts(hidden_states.flatten(0, 1), indices, weights).view_as(hidden_states)


def _eager_attn(module, q, k, v, attention_mask, scaling, dropout, **kwargs):
    score = (q @ repeat_kv(k, module.kv_groups).transpose(-2, -1)) * scaling
    if attention_mask is not None:
        score = score + attention_mask
    if module.sinks is not None:
        sink = module.sinks[None, :, None, None].expand(*score.shape[:-1], 1)
        score = torch.cat((score, sink), -1)
    score = score - score.max(dim=-1, keepdim=True).values
    weights = score.softmax(-1, dtype=score.dtype)
    if module.sinks is not None:
        weights = weights[..., :-1]
    weights = nn.functional.dropout(weights, dropout, module.training).to(v.dtype)
    return (weights @ repeat_kv(v, module.kv_groups)).transpose(1, 2), weights


class MiMoV2FlashAttn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        sliding = self.layer_type == "sliding_attention"
        heads = config.attn_heads
        kv = heads if sliding else config.kv_heads
        self.kv_groups = heads // kv
        self.sliding_window = config.sliding_window if sliding else None
        self.is_causal = True
        self.head_dim = config.head_dim
        self.value_head_dim = config.v_head_dim
        self.sinks = nn.Parameter(torch.empty(heads)) if sliding else None
        self.q = nn.Linear(config.hidden_size, heads * self.head_dim, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, kv * self.head_dim, bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, kv * self.value_head_dim, bias=config.attention_bias)
        self.out = nn.Linear(heads * self.value_head_dim, config.hidden_size, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        def heads(x, dim):
            return x.unflatten(-1, (-1, dim)).transpose(1, 2)

        q = heads(self.q(hidden_states), self.head_dim)
        k = heads(self.k(hidden_states), self.head_dim)
        v = heads(self.v(hidden_states), self.value_head_dim)
        if self.config.attention_value_scale is not None:
            v = v * self.config.attention_value_scale
        dim = position_embeddings[0].size(-1)
        qr, kr = apply_rotary_pos_emb(q[..., :dim], k[..., :dim], *position_embeddings)
        q = torch.cat((qr, q[..., dim:]), -1)
        k = torch.cat((kr, k[..., dim:]), -1)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attend = self.config.attention_plan.kernel or _eager_attn
        context, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            sliding_window=self.sliding_window,
            s_aux=self.sinks,
            **kwargs,
        )
        return self.out(context.flatten(2)), weights


class MiMoV2FlashDecoderLayer(DeepseekV3DecoderLayer):
    norm_class = MiMoV2FlashRMSNorm
    mlp_class = MiMoV2FlashMLP
    attn_class = MiMoV2FlashAttn
    moe_class = MiMoV2FlashMoE


class MiMoV2FlashModelBase(DeepseekV3ModelBase):
    # The checkpoint stores the router weight in float32, like the correction bias.
    strict_fp32_patterns = ["e_score_correction_bias", "router.weight"]

    config_class = MiMoV2FlashConfig
    attn_features = DeepseekV3ModelBase.attn_features - {FEATURE.ATTN_SDPA}
    _can_record_outputs = {
        "hidden_states": MiMoV2FlashDecoderLayer,
        "attentions": MiMoV2FlashAttn,
        "router_logits": OutputRecorder(MiMoV2FlashTopkRouter, index=0),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, MiMoV2FlashAttn) and module.sinks is not None:
            init.normal_(module.sinks, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, MiMoV2FlashRotaryEmbedding):
            module.reset_frequencies()


class MiMoV2FlashModel(MiMoV2FlashModelBase, MixtralModel):
    norm_class = MiMoV2FlashRMSNorm
    layer_class = MiMoV2FlashDecoderLayer
    rotary_class = MiMoV2FlashRotaryEmbedding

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
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            seen = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(seen, seen + states.size(1), device=states.device)[None]
        masks, angles = {}, {}
        for kind in dict.fromkeys(self.config.layer_types):
            mask_fn = create_sliding_window_causal_mask if kind == "sliding_attention" else create_causal_mask
            masks[kind] = mask_fn(self.config, states, attention_mask, cache, position_ids)
            angles[kind] = self.rotary_emb(states, position_ids, kind)
        for layer, kind in zip(self.layers, self.config.layer_types):
            states = layer(
                states,
                attention_mask=masks[kind],
                position_ids=position_ids,
                cache=cache,
                position_embeddings=angles[kind],
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(states), cache=cache)


class MiMoV2FlashForCausalLM(MiMoV2FlashModelBase, MixtralForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = MiMoV2FlashModel


__all__ = ["MiMoV2FlashModelBase", "MiMoV2FlashModel", "MiMoV2FlashForCausalLM"]
