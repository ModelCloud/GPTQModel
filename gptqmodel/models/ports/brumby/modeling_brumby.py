# Copyright 2024 HuggingFace Inc. team.
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Copyright 2025 Manifest AI
# SPDX-License-Identifier: Apache-2.0
# Modified by ModelCloud.ai, 2026: package-local Transformers 5 implementation,
# portable retention arithmetic, transactional recurrent cache, and padding.
"""Brumby with the publisher's projections and degree-2 power retention.

Norms, MLP and RoPE are the native Qwen3 modules Brumby inherits (same tensor
names). Retention is a portable Torch implementation; the optional
Triton/CUDA kernels are not qualified.
"""

import torch
from torch import nn
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from gptqmodel_torch.power_retention import exponential_retention
from gptqmodel_torch.power_retention import power_retention as power_retention

from ...dispatch import is_dispatch_cache
from ..native.qwen3.modeling_qwen3 import Qwen3MLP as BrumbyMLP
from ..native.qwen3.modeling_qwen3 import Qwen3RMSNorm as BrumbyRMSNorm
from ..native.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as BrumbyRotaryEmbedding
from ..native.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from .configuration_brumby import BrumbyConfig


class _PowerCacheLayer(CacheLayerMixin):
    """Short KV/gate tail plus degree-2 state; length counts compressed tokens."""

    def __init__(self):
        super().__init__()
        self.gates = self.valid = self.state = self.normalizer = None
        self.cumulative_length = 0

    def lazy_initialization(self, key_states, value_states):
        self.device, self.dtype = key_states.device, key_states.dtype
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        raise TypeError("Brumby requires keys, values AND retention gates")

    def get_seq_length(self):
        return self.cumulative_length

    def get_mask_sizes(self, query_length):
        return self.cumulative_length + query_length, 0

    def get_max_length(self):
        return -1

    def reset(self):
        self.keys = self.values = self.gates = self.valid = self.state = self.normalizer = None
        self.cumulative_length = 0
        self.is_initialized = False

    def reorder_cache(self, beam_idx):
        for name in ("keys", "values", "gates", "valid", "state", "normalizer"):
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor.index_select(0, beam_idx.to(tensor.device)))

    def batch_repeat_interleave(self, repeats):
        for name in ("keys", "values", "gates", "valid", "state", "normalizer"):
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor.repeat_interleave(repeats, dim=0))

    def batch_select_indices(self, indices):
        self.reorder_cache(indices)


class PowerAttentionDynamicCache(Cache):
    """Request-owned recurrent cache. Do not share a mutable cache across requests.

    No legacy/static/offloaded cache conversion is offered: a KV-only cache
    cannot represent the retention gates, state, normalizer and token count.
    """

    def __init__(self, config, batch_size=None, dtype=None, device=None):
        super().__init__(layers=[_PowerCacheLayer() for _ in range(config.num_hidden_layers)])
        self.config = config

    def crop(self, max_length):
        raise ValueError("Brumby recurrent state cannot be cropped; use a fresh cache")

    def offload(self, layer_idx, only_non_sliding=True):
        raise ValueError("Brumby cache offloading is not supported")


class BrumbyAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config, self.layer_idx = config, layer_idx
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.g_proj = nn.Linear(config.hidden_size, config.num_key_value_heads, bias=config.attention_bias)
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = BrumbyRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = BrumbyRMSNorm(self.head_dim, config.rms_norm_eps)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        query = self.q_norm(self.q_proj(hidden_states).view(shape)).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        value = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        gate = nn.functional.logsigmoid(self.g_proj(hidden_states).float()).transpose(1, 2)
        gate = gate * attention_mask[:, None, :]
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        paged = is_dispatch_cache(past_key_values)
        if paged:
            layer = _PowerCacheLayer()
            seen = past_key_values.get_seq_length()
            layer.cumulative_length = seen
            bounded_tail = not self.config.use_exp and self.config.chunk_size is not None
            if bounded_tail:
                if seen % self.config.chunk_size:
                    for name in ("keys", "values", "gates", "valid"):
                        setattr(layer, name, past_key_values.get_recurrent_state(("brumby", self.layer_idx, name)))
                for name in ("state", "normalizer"):
                    setattr(layer, name, past_key_values.get_recurrent_state(("brumby", self.layer_idx, name)))
            else:
                history_k, history_v = past_key_values.update(key, value, self.layer_idx)
                history_g, history_mask = past_key_values.update(
                    gate.unsqueeze(-1), attention_mask[:, None, :, None], ("brumby_gates", self.layer_idx)
                )
                if seen:
                    layer.keys, layer.values = history_k[:, :, :seen], history_v[:, :, :seen]
                    layer.gates, layer.valid = history_g[:, :, :seen, 0], history_mask[:, 0, :seen, 0]
        else:
            layer = past_key_values.layers[self.layer_idx] if past_key_values is not None else _PowerCacheLayer()
        if self.config.use_exp:
            pending = layer.cumulative_length
            key = torch.cat((layer.keys, key), 2) if layer.keys is not None else key
            value = torch.cat((layer.values, value), 2) if layer.values is not None else value
            valid = torch.cat((layer.valid, attention_mask), 1) if layer.valid is not None else attention_mask
            rows = pending + torch.arange(query.shape[2], device=query.device)
            cols = torch.arange(key.shape[2], device=query.device)
            allowed = cols[None, :] <= rows[:, None]
            if self.sliding_window is not None:
                allowed = allowed & (cols[None, :] > rows[:, None] - self.sliding_window)
            output = exponential_retention(
                query,
                key,
                value,
                allowed[None, None] & valid[:, None, None, :],
                self.scaling,
                self.config.attention_dropout if self.training else 0.0,
            )
            layer.keys, layer.values, layer.valid = key, value, valid
            layer.cumulative_length += query.shape[2]
            layer.is_initialized = True
        else:
            output = power_retention(
                query, key, value, gate, attention_mask, layer, self.config.chunk_size, self.scaling
            )
        if paged and bounded_tail:
            for name in ("keys", "values", "gates", "valid", "state", "normalizer"):
                state = getattr(layer, name)
                if state is not None:
                    past_key_values.update_recurrent_state(state, ("brumby", self.layer_idx, name))
        return self.o_proj(output.transpose(1, 2).reshape(*hidden_states.shape[:-1], -1).contiguous()), None


class BrumbyDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = BrumbyAttention(config, layer_idx)
        self.mlp = BrumbyMLP(config)
        self.input_layernorm = BrumbyRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = BrumbyRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None, **kwargs):
        residual = hidden_states
        hidden_states, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, attention_mask, past_key_values
        )
        hidden_states = residual + hidden_states
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class BrumbyPreTrainedModel(PreTrainedModel):
    config_class = BrumbyConfig
    base_model_prefix = "model"
    _no_split_modules = ["BrumbyDecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_attention_backend = False
    _can_compile_fullgraph = False
    supports_gradient_checkpointing = True
    _can_record_outputs = {"hidden_states": BrumbyDecoderLayer}


class BrumbyModel(BrumbyPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([BrumbyDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = BrumbyRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = BrumbyRotaryEmbedding(config)
        self.post_init()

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
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if cache is not None and not isinstance(cache, PowerAttentionDynamicCache) and not is_dispatch_cache(cache):
            raise TypeError("Brumby requires PowerAttentionDynamicCache, not a KV-only or legacy cache")
        if cache is not None and not use_cache:
            raise ValueError("A Brumby cache requires use_cache=True; omit it for an independent forward")
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length = hidden_states.shape[:2]
        past = cache.get_seq_length() if cache is not None else 0
        if attention_mask is None:
            valid = torch.ones((batch, length), device=hidden_states.device, dtype=torch.bool)
        else:
            if attention_mask.ndim != 2 or attention_mask.shape != (batch, past + length):
                raise ValueError("Brumby attention_mask must be [batch, past_length + input_length]")
            valid = attention_mask[:, -length:].to(device=hidden_states.device, dtype=torch.bool)
        if position_ids is None:
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1).sub(1).clamp_min(0)[:, -length:]
            else:
                position_ids = torch.arange(past, past + length, device=hidden_states.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(hidden_states, position_ids.to(hidden_states.device))
        active_cache = cache
        if use_cache and active_cache is None:
            active_cache = PowerAttentionDynamicCache(self.config)
        snapshots = [vars(layer).copy() for layer in active_cache.layers] if isinstance(active_cache, PowerAttentionDynamicCache) else None
        try:
            for decoder_layer in self.layers:
                hidden_states = decoder_layer(
                    hidden_states, attention_mask=valid, position_embeddings=position_embeddings, past_key_values=active_cache
                )
            hidden_states = self.norm(hidden_states)
        except Exception:
            if snapshots is not None:
                for layer, snapshot in zip(active_cache.layers, snapshots):
                    layer.__dict__.clear()
                    layer.__dict__.update(snapshot)
            raise
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=active_cache)


class BrumbyForCausalLM(BrumbyPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = BrumbyModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
        # The publisher's kernel prefill_chunk_size predates HF's generation
        # option of the same name. Do not silently enable HF chunking from it.
        self.generation_config.prefill_chunk_size = None

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, *args, **kwargs):
        if generation_config.cache_implementation not in (None, "dynamic"):
            raise ValueError("Brumby supports only its dynamic power-retention cache")
        if generation_config.is_assistant:
            raise ValueError("Brumby recurrent cache cannot support speculative rollback")
        cache = model_kwargs.get("cache")
        if cache is not None and not isinstance(cache, PowerAttentionDynamicCache):
            raise TypeError("Brumby requires PowerAttentionDynamicCache")
        if generation_config.use_cache and cache is None:
            model_kwargs["cache"] = PowerAttentionDynamicCache(self.config)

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
        snapshots = (
            [vars(layer).copy() for layer in cache.layers]
            if isinstance(cache, PowerAttentionDynamicCache)
            else None
        )
        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
            indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(outputs.last_hidden_state[:, indices, :])
            loss = (
                self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)
                if labels is not None
                else None
            )
        except Exception:
            # Decoder-level rollback alone does not cover LM-head/loss errors.
            # All cache changes replace tensors, so a shallow snapshot restores
            # the entire request's original storage without cloning large state.
            if snapshots is not None:
                for layer, snapshot in zip(cache.layers, snapshots):
                    layer.__dict__.clear()
                    layer.__dict__.update(snapshot)
            raise
        return CausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values, hidden_states=outputs.hidden_states
        )
