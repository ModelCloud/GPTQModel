# Copyright 2023 Baichuan Inc. All Rights Reserved.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the repository LICENSE.
"""Baichuan fused-MHA decoder adapted for Transformers 5 Cache/GenerationMixin.

Covers Baichuan 1/2 7B (RoPE) and 13B (ALiBi), with Baichuan 2's NormHead.
No checkpoint Python, optional CUDA imports, global registration,
mutable position caches, or first-forward weight normalization are used.
"""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationMixin
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.utils.deprecation import deprecate_kwarg

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.baichuan_layers import (
    Attention,
    NormHead,
    RMSNorm,
    RotaryEmbedding,
    attention_bias,
    document_mask,
)

from ...dispatch import is_dispatch_cache
from ..model_entry import TypedPreTrainedModel
from .configuration_baichuan import BaichuanConfig


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_values=None, output_attentions=False, use_cache=False, **kwargs):
        residual = hidden_states
        attention, weights = self.self_attn(
            self.input_layernorm(hidden_states), attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past_key_values,
            output_attentions=output_attentions, use_cache=use_cache,
        )
        hidden_states = residual + attention
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, weights


class BaichuanPreTrainedModel(TypedPreTrainedModel):
    config_class = BaichuanConfig
    base_model_prefix = "model"
    _no_split_modules = ["DecoderLayer"]
    _supports_sdpa = False
    _supports_flash_attn = False

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, RotaryEmbedding) and hasattr(module, "inv_freq"):
            with torch.no_grad():
                module.inv_freq.copy_(module.frequencies(module.inv_freq.device))


class BaichuanModel(BaichuanPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([DecoderLayer(config, i) for i in range(config.layers_hidden)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, use_cache=None,
                output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        use_cache = self.config.use_cache if use_cache is None else use_cache
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        output_hidden_states = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        return_dict = self.config.return_dict if return_dict is None else return_dict
        if cache is not None and not isinstance(cache, Cache) and not is_dispatch_cache(cache):
            raise TypeError("Baichuan Transformers 5 expects a Cache, not legacy tuple past_key_values")
        if cache is not None and not isinstance(cache, DynamicCache) and not is_dispatch_cache(cache):
            raise TypeError("Baichuan currently supports DynamicCache only")
        if not use_cache and cache is not None:
            raise ValueError("past_key_values requires use_cache=True")
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length, _ = hidden_states.shape
        past = cache.get_seq_length() if cache is not None else 0
        total = past + length
        positions = torch.arange(past, total, device=hidden_states.device)
        if position_ids is None:
            position_ids = positions.unsqueeze(0)
        if position_ids.shape[-1] != length:
            raise ValueError("position_ids must describe the current query tokens")
        # Validate context before publishing any cache entries: malformed
        # attention input can be corrected and retried with the same Cache.
        alibi = self.config.position_embedding_type == "alibi"
        allowed = document_mask(hidden_states, length, past, attention_mask, alibi)
        mask = attention_bias(hidden_states, allowed, self.config.num_attention_heads if alibi else None,
                              relative_positions=positions if self.training else None)
        active_cache = (cache if cache is not None else DynamicCache(config=self.config)) if use_cache else None
        all_hidden, all_attn = (() if output_hidden_states else None), (() if output_attentions else None)
        for layer in self.layers:
            if output_hidden_states:
                all_hidden += (hidden_states,)
            hidden_states, attn = layer(hidden_states, attention_mask=mask, position_ids=position_ids,
                                        past_key_values=active_cache, use_cache=use_cache,
                                        output_attentions=output_attentions)
            if output_attentions:
                all_attn += (attn,)
        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden += (hidden_states,)
        output = BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=active_cache,
                                        hidden_states=all_hidden, attentions=all_attn)
        return output if return_dict else output.to_tuple()


class BaichuanForCausalLM(BaichuanPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = BaichuanModel(config)
        head = NormHead if config.normalize_lm_head else nn.Linear
        self.lm_head = head(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, labels=None, use_cache=None,
                output_attentions=None, output_hidden_states=None, return_dict=None,
                logits_to_keep=0, **kwargs):
        return_dict = self.config.return_dict if return_dict is None else return_dict
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask,
                             position_ids=position_ids, past_key_values=cache,
                             inputs_embeds=inputs_embeds, use_cache=use_cache,
                             output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                             return_dict=True, **kwargs)
        hidden = outputs.last_hidden_state
        if labels is None:
            hidden = hidden[:, -logits_to_keep:, :] if isinstance(logits_to_keep, int) else hidden[:, logits_to_keep, :]
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shifted = logits[:, :-1].contiguous().view(-1, self.config.vocab)
            loss = F.cross_entropy(shifted, labels[:, 1:].contiguous().view(-1).to(logits.device))
            loss = loss + self.config.z_loss_weight * shifted.max(-1).values.square().mean()
        output = CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=outputs.past_key_values,
                                       hidden_states=outputs.hidden_states, attentions=outputs.attentions)
        return output if return_dict else output.to_tuple()


BaiChuanForCausalLM = BaichuanForCausalLM
