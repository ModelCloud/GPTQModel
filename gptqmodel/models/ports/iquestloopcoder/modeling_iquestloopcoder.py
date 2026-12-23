# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned IQuest looped Coder decoder on the Transformers 5.26 ABI."""

from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel_torch.attention import eager_masked_grouped_attention as eager_attention_forward
from gptqmodel_torch.attention import split_heads
from gptqmodel_torch.llama_layers import LlamaRMSNorm as TorchLlamaRMSNorm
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

    def validate(self):
        if len(self.layers) != self.depth:
            raise ValueError("IQuestLoopCoder cache depth does not match the model")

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
            raise ValueError("Pass one requires first-pass keys and values")
        return layer.keys, layer.values

    def local_key_value(self, layer_idx, pass_index):
        self._check_layer(layer_idx)
        layer = self.local.get((pass_index, layer_idx))
        if layer is None or not layer.is_initialized:
            return None
        return layer.keys, layer.values

    def local_seq_length(self, layer_idx, pass_index):
        self._check_layer(layer_idx)
        layer = self.local.get((pass_index, layer_idx))
        return 0 if layer is None else layer.get_seq_length()

    def update_local(self, key_states, value_states, layer_idx, pass_index):
        self._check_layer(layer_idx)
        if key_states.shape != value_states.shape:
            raise ValueError("Cached keys and values must have the same shape")
        if pass_index < 1 or pass_index >= self.loop_num:
            raise ValueError("Local caches exist only for later passes")
        layer = self.local.get((pass_index, layer_idx))
        if layer is None:
            layer = DynamicLayer()
            self.local[(pass_index, layer_idx)] = layer
        if layer.is_initialized:
            if (
                layer.keys.shape[:2] != key_states.shape[:2]
                or layer.keys.shape[-1] != key_states.shape[-1]
            ):
                raise ValueError("Cached batch, heads and head_dim must match incoming states")
            key_states = torch.cat((layer.keys, key_states), dim=-2)
            value_states = torch.cat((layer.values, value_states), dim=-2)
        full_key, full_value = key_states, value_states
        keep = max(self.window - 1, 0)
        layer.keys = full_key[..., -keep:, :].clone() if keep else full_key[..., :0, :].clone()
        layer.values = full_value[..., -keep:, :].clone() if keep else full_value[..., :0, :].clone()
        layer.device = full_key.device
        layer.is_initialized = True
        return full_key, full_value

    def get_seq_length(self, layer_idx=0):
        return super().get_seq_length(layer_idx)

    def get_query_offset(self, layer_idx=0):
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length, layer_idx):
        return self.layers[layer_idx].get_mask_sizes(query_length)

    def reset(self):
        super().reset()
        for layer in self.local.values():
            layer.reset()
        self.local.clear()

    def crop(self, tokens_to_remove):
        if tokens_to_remove > 0:
            raise ValueError("IQuestLoopCoderCache.crop expects a non-positive token count")
        for layer in self.layers:
            layer.crop(tokens_to_remove)
        for layer in self.local.values():
            layer.crop(tokens_to_remove)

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


class QueryGate(nn.Module):
    """Per-head scalar gate over the RoPE-transformed query."""

    def __init__(self, heads, head_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(heads, head_dim))
        self.bias = nn.Parameter(torch.zeros(heads))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, query):
        logits = (query * self.weight[None, :, None, :]).sum(dim=-1) + self.bias[None, :, None]
        return torch.sigmoid(logits).unsqueeze(-1)


class IQuestLoopCoderAttention(DenseGqaAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.query_gate = QueryGate(config.attention_heads, self.head_dim)
        self.config = config

    def _attention(self, query, key, value, mask, **kwargs):
        interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        return interface(
            self,
            query,
            key,
            value,
            mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )[0]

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
        **kwargs,
    ):
        batch, length = hidden_states.shape[:2]
        query = split_heads(self.q(hidden_states), self.head_dim).transpose(1, 2)
        key = split_heads(self.k(hidden_states), self.head_dim).transpose(1, 2)
        value = split_heads(self.v(hidden_states), self.head_dim).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)

        if pass_index == 0:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                global_key, global_value = cache.update_global(key, value, self.layer_idx)
            else:
                global_key, global_value = key, value
            context = self._attention(query, global_key, global_value, attention_mask, **kwargs)
        else:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                global_key, global_value = cache.global_key_value(self.layer_idx)
            else:
                raise ValueError("Pass one requires first-pass keys and values")

            if replay_local_key_value is not None:
                prior_key, prior_value = replay_local_key_value
                local_key = torch.cat((prior_key, key), dim=-2)
                local_value = torch.cat((prior_value, value), dim=-2)
            elif cache is not None:
                local_key, local_value = cache.update_local(
                    key, value, self.layer_idx, pass_index
                )
            else:
                local_key, local_value = key, value

            global_context = self._attention(
                query, global_key, global_value, attention_mask, **kwargs
            )
            local_context = self._attention(
                query, local_key, local_value, local_attention_mask, **kwargs
            )
            gate = self.query_gate(query).transpose(1, 2)
            context = gate * global_context + (1.0 - gate) * local_context

        context = self.out(context.reshape(batch, length, -1))
        return context, None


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
        position_embeddings=None,
        attention_mask=None,
        cache=None,
        pass_index=0,
        local_attention_mask=None,
        replay_global_key_value=None,
        replay_local_key_value=None,
        **kwargs,
    ):
        residual = hidden_states
        attention, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            pass_index=pass_index,
            local_attention_mask=local_attention_mask,
            replay_global_key_value=replay_global_key_value,
            replay_local_key_value=replay_local_key_value,
            **kwargs,
        )
        hidden_states = residual + attention
        residual = hidden_states
        return residual + self.mlp(self.post_attention_layernorm(hidden_states))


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

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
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
        if cache is not None and not isinstance(cache, IQuestLoopCoderCache):
            raise ValueError("iquestloopcoder requires its package-owned loop cache")
        if cache is None:
            cache = IQuestLoopCoderCache(self.config)
        cache.validate()
        returned_cache = cache if use_cache else None

        past_length = cache.get_seq_length()
        if position_ids is None:
            position_ids = (
                torch.arange(hidden_states.size(1), device=hidden_states.device) + past_length
            ).unsqueeze(0)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        global_mask = create_causal_mask(
            self.config,
            hidden_states,
            attention_mask,
            cache,
            position_ids,
            layer_idx=0,
            allow_is_causal_skip=False,
        )
        window_config = SimpleNamespace(
            _attn_implementation=self.config._attn_implementation,
            is_causal=True,
            sliding_window=self.config.loop_window_size,
        )
        for pass_index in range(self.config.loop_num):
            local_mask = None
            if pass_index:
                local_prior = cache.local_seq_length(0, pass_index)
                local_view = _MaskView(
                    past_length,
                    local_prior + hidden_states.size(1),
                    past_length - local_prior,
                )
                local_mask = create_sliding_window_causal_mask(
                    window_config,
                    hidden_states,
                    attention_mask,
                    local_view,
                    position_ids,
                    layer_idx=0,
                    allow_is_causal_skip=False,
                )
            for layer in self.layers:
                hidden_states = layer(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=global_mask,
                    cache=cache,
                    pass_index=pass_index,
                    local_attention_mask=local_mask,
                    **kwargs,
                )
        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            past_key_values=returned_cache,
        )


class IQuestLoopCoderForCausalLM(IQuestLoopCoderPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = IQuestLoopCoderModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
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
            past_key_values=output.past_key_values,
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
