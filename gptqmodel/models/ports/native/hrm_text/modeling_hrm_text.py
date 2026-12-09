# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Hierarchical recurrent text decoder with independently cached low- and high-level cycles."""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs
from ..llama.modeling_llama import (
    LlamaPreTrainedModel,
    LlamaRotaryEmbedding,
    LlamaMLP,
    apply_rotary_pos_emb,
    rotate_half,
    repeat_kv,
    eager_attention_forward,
)
from ..mistral import modeling_mistral as decoder
from .configuration_hrm_text import HrmTextConfig


class HrmTextRMSNorm(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x):
        values = x.float()
        return (values * torch.rsqrt(values.square().mean(-1, True) + self.variance_epsilon)).to(x.dtype)


class HrmTextMLP(LlamaMLP):
    pass


class HrmTextAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = 1
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        width = config.num_attention_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)
        self.o_proj = nn.Linear(width, config.hidden_size, bias=config.attention_bias)
        self.gate_proj = nn.Linear(config.hidden_size, width, bias=config.attention_bias)

    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, cycle_offset=0, **kwargs
    ):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q, k, v = [m(hidden_states).reshape(shape).transpose(1, 2) for m in (self.q_proj, self.k_proj, self.v_proj)]
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx + cycle_offset)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        out, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(out.flatten(2) * self.gate_proj(hidden_states).sigmoid()), weights


class HrmTextDecoderLayer(decoder.MistralDecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = HrmTextAttention(config, layer_idx)
        self.mlp = HrmTextMLP(config)
        self.input_layernorm = HrmTextRMSNorm(config.rms_norm_eps)
        self.post_attention_layernorm = HrmTextRMSNorm(config.rms_norm_eps)


class HrmTextStack(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(HrmTextDecoderLayer(config, i) for i in range(config.num_layers_per_stack))
        self.final_norm = HrmTextRMSNorm(config.rms_norm_eps)

    def forward(
        self, hidden_states, attention_mask=None, cache=None, position_embeddings=None, cycle_offset=0, **kwargs
    ):
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                cache=cache,
                position_embeddings=position_embeddings,
                cycle_offset=cycle_offset,
                **kwargs,
            )
        return self.final_norm(hidden_states)


class HrmTextRotaryEmbedding(LlamaRotaryEmbedding):
    pass


class HrmTextPreTrainedModel(LlamaPreTrainedModel):
    config_class = HrmTextConfig
    _no_split_modules = ["HrmTextDecoderLayer"]
    _can_record_outputs = {"hidden_states": HrmTextDecoderLayer, "attentions": HrmTextAttention}


class HrmTextModel(HrmTextPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.rotary_emb = HrmTextRotaryEmbedding(config)
        self.L_module = HrmTextStack(config)
        self.H_module = HrmTextStack(config)
        self.z_L_init = nn.Parameter(torch.zeros(config.hidden_size), requires_grad=False)
        self.embedding_scale = config.embedding_scale
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        token_type_ids=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one text representation")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        high = x * self.embedding_scale
        low = self.z_L_init.to(x).expand_as(x)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.size(1), device=x.device) + start)[None, :]
        prefix = None
        if self.config.prefix_lm and token_type_ids is not None:

            def prefix(b, h, q, k):
                return (token_type_ids[b, q] == 1) & (token_type_ids[b, k] == 1)

        mask = create_causal_mask(self.config, x, attention_mask, cache, position_ids, or_mask_function=prefix)
        rotary = self.rotary_emb(x, position_ids)
        offset = 0
        grad_history = ([1] * self.config.H_cycles + self.config.L_bp_cycles)[-self.config.H_cycles :]
        track_grad = torch.is_grad_enabled()
        for ngrad in grad_history:
            for i in range(self.config.L_cycles):
                with torch.set_grad_enabled(track_grad and (not self.training or i >= self.config.L_cycles - ngrad)):
                    low = self.L_module(
                        high + low,
                        attention_mask=mask,
                        cache=cache,
                        position_embeddings=rotary,
                        cycle_offset=offset,
                        **kwargs,
                    )
                offset += self.config.num_layers_per_stack
            high = self.H_module(
                high + low, attention_mask=mask, cache=cache, position_embeddings=rotary, cycle_offset=offset, **kwargs
            )
            offset += self.config.num_layers_per_stack
        return BaseModelOutputWithPast(last_hidden_state=high, cache=cache)


class HrmTextForCausalLM(HrmTextPreTrainedModel, decoder.MistralForCausalLM):
    decoder_class = HrmTextModel


__all__ = ["HrmTextForCausalLM", "HrmTextModel", "HrmTextPreTrainedModel"]
