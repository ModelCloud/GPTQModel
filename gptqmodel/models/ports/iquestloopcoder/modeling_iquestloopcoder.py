# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned IQuest looped Coder decoder on the Transformers 5.26 ABI."""

from functools import wraps
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import eager_masked_grouped_attention as eager_attention_forward
from gptqmodel_torch.attention import split_heads
from gptqmodel_torch.iquestloopcoder_layers import (
    QueryGate,
    guard_iquest_cache,
    iquest_eager_attention_mask,
    iquest_local_attention_mask,
)
from gptqmodel_torch.llama_layers import LlamaRMSNorm as TorchLlamaRMSNorm
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_pos_emb

from ..native.auto import NativePreTrainedModel
from ..native.dense_attention import DenseGqaAttention
from ..native.dense_mlp import DenseDecoderMLP
from ..rotary import RotaryEmbedding
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    Cache,
    CausalLMOutputWithPast,
    DynamicLayer,
    GenerationMixin,
    GradientCheckpointingLayer,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_iquestloopcoder import IQuestLoopCoderConfig


class IQuestLoopCoderRMSNorm(TorchLlamaRMSNorm):
    pass


class IQuestLoopCoderRotaryEmbedding(RotaryEmbedding):
    pass


class IQuestLoopCoderCache(Cache):
    """Shared first-pass history plus a bounded local cache for each later pass."""

    def __init__(self, config):
        self.depth = config.layers_hidden
        self.loop_num = config.loop_num
        self.window = config.loop_window_size
        super().__init__(layers=[DynamicLayer() for _ in range(self.depth)])
        self.local = {}

    def validate(self, config):
        geometry = (config.layers_hidden, config.loop_num, config.loop_window_size)
        if (self.depth, self.loop_num, self.window) != geometry:
            raise ValueError("IQuestLoopCoder cache geometry does not match the model")

    def _check_layer(self, layer_idx):
        if type(layer_idx) is not int or layer_idx < 0 or layer_idx >= self.depth:
            raise IndexError("IQuestLoopCoder cache layer index is out of range")

    def update_global(self, key_states, value_states, layer_idx):
        self._check_layer(layer_idx)
        if key_states.shape != value_states.shape:
            raise ValueError("Cached keys and values must have the same shape")
        layer = self.layers[layer_idx]
        if layer.is_initialized and (
            layer.keys.shape[:2] != key_states.shape[:2]
            or layer.keys.shape[-1] != key_states.shape[-1]
        ):
            raise ValueError("Cached batch, heads and head_dim must match incoming states")
        return layer.update(key_states, value_states)

    def global_key_value(self, layer_idx):
        self._check_layer(layer_idx)
        layer = self.layers[layer_idx]
        if not layer.is_initialized:
            raise ValueError("Later passes require first-pass keys and values")
        return layer.keys, layer.values

    def local_key_value(self, layer_idx, pass_index):
        self._check_layer(layer_idx)
        layer = self.local.get((pass_index, layer_idx))
        if layer is None or not layer.is_initialized:
            return None
        start = max(0, layer.get_seq_length() - self.window + 1)
        return layer.keys[..., start:, :], layer.values[..., start:, :]

    def local_seq_length(self, layer_idx, pass_index):
        self._check_layer(layer_idx)
        layer = self.local.get((pass_index, layer_idx))
        return 0 if layer is None else min(layer.get_seq_length(), self.window - 1)

    def update_local(self, key_states, value_states, layer_idx, pass_index):
        self._check_layer(layer_idx)
        if key_states.shape != value_states.shape:
            raise ValueError("Cached keys and values must have the same shape")
        if pass_index < 1 or pass_index >= self.loop_num:
            raise ValueError("Local caches exist only for later passes")
        if self.window == 1:
            return key_states, value_states

        slot = (pass_index, layer_idx)
        layer = self.local.get(slot)
        if layer is None:
            layer = self.local[slot] = DynamicLayer()
        prior_length = layer.get_seq_length()
        if layer.is_initialized and (
            layer.keys.shape[:2] != key_states.shape[:2]
            or layer.keys.shape[-1] != key_states.shape[-1]
        ):
            raise ValueError("Cached batch, heads and head_dim must match incoming states")

        key, value = layer.update(key_states, value_states)
        start = max(0, prior_length - self.window + 1)
        if not self.is_recording_past(layer_idx) and key.size(-2) > self.window - 1:
            # Keep only the prior tokens needed by the next query. Own the
            # suffix storage so a long prefill can release its allocation.
            layer.keys = key[..., 1 - self.window:, :].clone()
            layer.values = value[..., 1 - self.window:, :].clone()
        return key[..., start:, :], value[..., start:, :]

    def snapshot(self):
        # Global updates only append. Keep lengths instead of pinning a second
        # full prefix. Local appends replace the window, so retain its tensors.
        return (
            [layer.get_seq_length() for layer in self.layers],
            {slot: (layer, layer.keys, layer.values) for slot, layer in self.local.items()},
        )

    def restore(self, state):
        lengths, local = state
        for layer, length in zip(self.layers, lengths, strict=True):
            if not length:
                layer.reset()
            else:
                # A failed allocation can leave only the key append complete.
                layer.keys = layer.keys[..., :length, :]
                layer.values = layer.values[..., :length, :]
        self.local.clear()
        for slot, (layer, key, value) in local.items():
            layer.keys, layer.values = key, value
            self.local[slot] = layer

    def reset(self):
        super().reset()
        self.local.clear()
        self.stop_recording()

    def stop_recording(self):
        for layer in self.layers:
            layer.record_past = False

    def activate_past_recording(self, **kwargs):
        # Draft forwards retain the old local suffix until crop commits them.
        for layer in self.layers:
            layer.record_past = True

    def crop(self, tokens_to_remove):
        if tokens_to_remove > 0:
            raise ValueError("IQuestLoopCoderCache.crop expects a non-positive token count")
        for (_, layer_idx), layer in self.local.items():
            full_remaining = max(0, self.get_seq_length(layer_idx) + tokens_to_remove)
            remaining = max(0, layer.get_seq_length() + tokens_to_remove)
            if remaining < min(full_remaining, self.window - 1):
                raise RuntimeError("IQuestLoopCoder cache cannot restore discarded local history")

        super().crop(tokens_to_remove)
        for layer in self.local.values():
            length = layer.get_seq_length()
            end = max(0, length + tokens_to_remove)
            start = max(0, end - self.window + 1)
            if start or end != length:
                layer.keys = layer.keys[..., start:end, :].clone()
                layer.values = layer.values[..., start:end, :].clone()

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)
        for layer in self.local.values():
            layer.reorder_cache(beam_idx)

    def batch_repeat_interleave(self, repeats):
        super().batch_repeat_interleave(repeats)
        for layer in self.local.values():
            layer.batch_repeat_interleave(repeats)

    def batch_select_indices(self, indices):
        super().batch_select_indices(indices)
        for layer in self.local.values():
            layer.batch_select_indices(indices)


class _MaskView:
    def __init__(self, query_offset, kv_length, kv_offset):
        self.query_offset = query_offset
        self.kv_length = kv_length
        self.kv_offset = kv_offset

    def get_query_offset(self, layer_idx=0):
        del layer_idx
        return self.query_offset

    def get_mask_sizes(self, query_length, layer_idx=0):
        del layer_idx, query_length
        return self.kv_length, self.kv_offset


class IQuestLoopCoderAttention(DenseGqaAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.query_gate = QueryGate(config.attention_heads, self.head_dim)
        self.config = config

    def _attention(self, q, k, v, mask, **kwargs):
        interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        return interface(
            self,
            q,
            k,
            v,
            mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )

    def forward(
        self,
        hidden_states,
        position_embeddings=None,
        attention_mask=None,
        cache=None,
        pass_index=0,
        local_attention_mask=None,
        replay_global_key_value=None,
        replay_local_key_value=None,
        return_key_value=False,
        **kwargs,
    ):
        batch, length = hidden_states.shape[:2]
        q = split_heads(self.q(hidden_states), self.head_dim).transpose(1, 2)
        k = split_heads(self.k(hidden_states), self.head_dim).transpose(1, 2)
        v = split_heads(self.v(hidden_states), self.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)

        if pass_index == 0:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                global_key, global_value = cache.update_global(k, v, self.layer_idx)
            else:
                global_key, global_value = k, v
            context, weights = self._attention(q, global_key, global_value, attention_mask, **kwargs)
        else:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                global_key, global_value = cache.global_key_value(self.layer_idx)
            else:
                raise ValueError("Later passes require first-pass keys and values")

            if replay_local_key_value is not None:
                prior_key, prior_value = replay_local_key_value
                local_key = torch.cat((prior_key, k), dim=-2)
                local_value = torch.cat((prior_value, v), dim=-2)
            elif cache is not None:
                local_key, local_value = cache.update_local(k, v, self.layer_idx, pass_index)
            else:
                local_key, local_value = k, v

            global_context, global_weights = self._attention(
                q, global_key, global_value, attention_mask, **kwargs
            )
            local_context, local_weights = self._attention(
                q, local_key, local_value, local_attention_mask, **kwargs
            )
            gate = self.query_gate(q)
            context_gate = gate.transpose(1, 2)
            context = context_gate * global_context + (1.0 - context_gate) * local_context
            weights = None
            if kwargs.get("output_attentions") and global_weights is not None and local_weights is not None:
                # Report the marginal attention over token positions across both contexts.
                local_weights = F.pad(local_weights, (global_key.size(-2) - local_key.size(-2), 0))
                weights = gate * global_weights + (1.0 - gate) * local_weights

        context = self.out(context.reshape(batch, length, -1))
        if return_key_value:
            return context, weights, k, v
        return context, weights


class IQuestLoopCoderDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = IQuestLoopCoderAttention(config, layer_idx)
        self.mlp = DenseDecoderMLP(config)
        self.input_layernorm = IQuestLoopCoderRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = IQuestLoopCoderRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states,
        global_key=None,
        global_value=None,
        *,
        position_embeddings=None,
        attention_mask=None,
        cache=None,
        pass_index=0,
        local_attention_mask=None,
        replay_global_key_value=None,
        replay_local_key_value=None,
        return_key_value=False,
        **kwargs,
    ):
        if global_key is not None:
            replay_global_key_value = (global_key, global_value)
        residual = hidden_states
        attention = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            pass_index=pass_index,
            local_attention_mask=local_attention_mask,
            replay_global_key_value=replay_global_key_value,
            replay_local_key_value=replay_local_key_value,
            return_key_value=return_key_value,
            **kwargs,
        )
        hidden_states = residual + attention[0]
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        if return_key_value:
            return hidden_states, attention[2], attention[3]
        return hidden_states


class IQuestLoopCoderPreTrainedModel(NativePreTrainedModel):
    config_class = IQuestLoopCoderConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["IQuestLoopCoderDecoderLayer"]
    _supports_sdpa = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": IQuestLoopCoderDecoderLayer,
        "attentions": IQuestLoopCoderAttention,
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, QueryGate):
            init.zeros_(module.weight)
            init.zeros_(module.bias)


class IQuestLoopCoderModel(IQuestLoopCoderPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(
            self.vocab_size, config.hidden_size, padding_idx=self.padding_idx
        )
        self.layers = nn.ModuleList(
            IQuestLoopCoderDecoderLayer(config, index)
            for index in range(config.layers_hidden)
        )
        self.norm = IQuestLoopCoderRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = IQuestLoopCoderRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @guard_iquest_cache(IQuestLoopCoderCache)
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
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden_states = (
            self.token_embedding(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        checkpointing = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if checkpointing and cache is not None:
            raise ValueError("Activation checkpointing requires a forward without a decoding cache")
        # A transient first-pass K/V store must not disable the mask
        # builder's packed-sequence detection on cacheless forwards.
        detect_packing = position_ids is not None and cache is None and (not use_cache or checkpointing)
        if cache is None:
            cache = IQuestLoopCoderCache(self.config)
        elif not isinstance(cache, IQuestLoopCoderCache):
            raise ValueError("iquestloopcoder requires its package-owned loop cache")
        cache.validate(self.config)
        returned_cache = cache if use_cache and not checkpointing else None

        past_length = cache.get_seq_length()
        if position_ids is None:
            position_ids = (
                torch.arange(hidden_states.size(1), device=hidden_states.device) + past_length
            ).unsqueeze(0)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        eager = self.config._attn_implementation == "eager"
        if eager:
            attention_mask = iquest_eager_attention_mask(attention_mask)
        global_mask = create_causal_mask(
            self.config,
            hidden_states,
            attention_mask,
            None if detect_packing else cache,
            position_ids,
            layer_idx=0,
            allow_is_causal_skip=False,
        )
        window_config = SimpleNamespace(
            _attn_implementation=self.config._attn_implementation,
            is_causal=True,
            sliding_window=self.config.loop_window_size,
        )
        length = hidden_states.size(1)
        for pass_index in range(self.config.loop_num):
            local_mask = None
            if pass_index:
                local_prior = cache.local_seq_length(0, pass_index)
                key_offset = past_length - local_prior
                if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4:
                    local_mask = iquest_local_attention_mask(
                        attention_mask, query_offset=past_length, key_offset=key_offset,
                        length=length, window=self.config.loop_window_size, device=hidden_states.device, eager=eager,
                    )
                else:
                    local_view = _MaskView(past_length, local_prior + length, key_offset)
                    local_mask = create_sliding_window_causal_mask(
                        window_config,
                        hidden_states,
                        attention_mask,
                        None if detect_packing else local_view,
                        position_ids,
                        layer_idx=0,
                        allow_is_causal_skip=False,
                    )
            layer_inputs = {
                **kwargs,
                "position_embeddings": position_embeddings,
                "attention_mask": global_mask,
                "pass_index": pass_index,
                "local_attention_mask": local_mask,
            }
            for layer_idx, layer in enumerate(self.layers):
                if not checkpointing:
                    hidden_states = layer(hidden_states, cache=cache, **layer_inputs)
                elif pass_index == 0:
                    # A recomputed layer must be pure. Save its returned K/V
                    # here, outside the checkpointed function.
                    hidden_states, k, v = layer(hidden_states, return_key_value=True, **layer_inputs)
                    cache.update_global(k, v, layer_idx)
                else:
                    k, v = cache.global_key_value(layer_idx)
                    hidden_states = layer(hidden_states, k, v, **layer_inputs)
        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            cache=returned_cache,
        )


class IQuestLoopCoderForCausalLM(IQuestLoopCoderPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = IQuestLoopCoderModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()
        describe_text_model(self)

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = inherit_module_node(self.lm_head, new_embeddings)

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length):
        if generation_config.use_cache and model_kwargs.get("cache") is None:
            if generation_config.cache_implementation not in (None, "dynamic"):
                raise ValueError("IQuestLoopCoder requires its dynamic loop cache")
            cache = IQuestLoopCoderCache(self.config)
            if generation_config.is_assistant:
                cache.activate_past_recording()
            model_kwargs["cache"] = cache
            return
        super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
        )

    @wraps(GenerationMixin._assisted_decoding)
    def _assisted_decoding(self, *args, **kwargs):
        cache = kwargs.get("cache")
        if not isinstance(cache, IQuestLoopCoderCache) or cache.is_recording_past(0):
            return super()._assisted_decoding(*args, **kwargs)
        try:
            return super()._assisted_decoding(*args, **kwargs)
        finally:
            # Restore ordinary bounded appends for callers reusing the result.
            cache.stop_recording()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @guard_iquest_cache(IQuestLoopCoderCache)
    @can_return_tuple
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
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        hidden = slice_logits_to_keep(output.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden).float()
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


IQuestLoopForCausalLM = IQuestLoopCoderForCausalLM


__all__ = [
    "IQuestLoopCoderAttention",
    "IQuestLoopCoderCache",
    "IQuestLoopCoderConfig",
    "IQuestLoopCoderDecoderLayer",
    "IQuestLoopCoderForCausalLM",
    "IQuestLoopCoderModel",
    "IQuestLoopCoderPreTrainedModel",
    "IQuestLoopForCausalLM",
    "QueryGate",
]
