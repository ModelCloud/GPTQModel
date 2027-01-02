# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned IQuest looped Coder decoder."""

from __future__ import annotations

from functools import wraps

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.cache_traits import MODEL_DYNAMIC_CACHE
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.iquestloopcoder_ops import (
    attn_context,
    is_additive_attn_mask,
    local_attn_masks,
    mix_loop_attn,
    prepare_attn_mask,
    rotate_qk,
    split_heads,
)
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import rms_norm
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..rotary import RotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .cache import IQuestLoopCoderCache, loop_geometry_from_config
from .configuration import IQuestLoopCoderConfig


class _RMSNorm(nn.Module):
    initialize_unit_gain = True

    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden):
        return self.weight * rms_norm(hidden, self.eps)


class QueryGate(nn.Module):
    """Per-head dense query gate outside the quantizable projections."""

    def __init__(self, num_heads, head_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(num_heads, head_dim))
        self.bias = nn.Parameter(torch.zeros(num_heads))

    def forward(self, query):
        return torch.sigmoid(
            (query * self.weight[None, :, None, :]).sum(dim=-1) + self.bias[None, :, None]
        )


def _default_causal_mask(query_length, key_length, query_offset, dtype, device):
    queries = query_offset + torch.arange(query_length, device=device)
    keys = query_offset + query_length - key_length + torch.arange(key_length, device=device)
    visible = queries[:, None] >= keys[None, :]
    mask = torch.zeros((1, 1, query_length, key_length), dtype=dtype, device=device)
    mask.masked_fill_(~visible[None, None, :, :], torch.finfo(dtype).min)
    return mask


class IQuestLoopCoderAttn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attn_heads = config.attn_heads
        self.kv_heads = config.kv_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.q = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        kv_width = self.kv_heads * self.head_dim
        self.k = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.query_gate = QueryGate(self.attn_heads, self.head_dim)

    def _backend(self):
        backend = self.config.resolved_attn
        if backend not in ("eager", "sdpa"):
            raise ValueError(f"IQuestLoopCoder supports eager and sdpa attention, got {backend!r}")
        return backend

    def _global_mask(self, attention_mask, key_length, query_length, query_offset, query_dtype):
        if attention_mask is not None:
            return attention_mask
        return _default_causal_mask(
            query_length, key_length, query_offset, query_dtype, self.query_gate.weight.device
        )

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_embeddings=None,
        cache=None,
        pass_index=0,
        query_offset=0,
        replay_global_key_value=None,
        replay_local_key_value=None,
        attention_mask_explicit=False,
        output_attentions=False,
    ):
        query = split_heads(self.q(hidden_states), self.head_dim).transpose(1, 2)
        key = split_heads(self.k(hidden_states), self.head_dim).transpose(1, 2)
        value = split_heads(self.v(hidden_states), self.head_dim).transpose(1, 2)
        if position_embeddings is None:
            raise ValueError("position_embeddings is required for looped attention")
        cos, sin = position_embeddings
        query, key = rotate_qk(query, key, cos, sin)
        backend = self._backend()
        query_length = query.shape[-2]
        if pass_index == 0:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                global_key, global_value = cache.update_global(self.layer_idx, key, value)
            else:
                global_key, global_value = key, value
            global_mask = self._global_mask(
                attention_mask,
                global_key.shape[-2],
                query_length,
                query_offset,
                query.dtype,
            )
            context, weights = attn_context(
                query,
                global_key,
                global_value,
                global_mask,
                scaling=self.scaling,
                backend=backend,
                dropout=self.config.attention_dropout,
                training=self.training,
                explicit_additive=attention_mask_explicit,
            )
        else:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                pair = cache.global_key_value(self.layer_idx)
                if pair is None:
                    raise RuntimeError("Missing first-pass global key/value context")
                global_key, global_value = pair
            else:
                raise RuntimeError("Missing first-pass global key/value context")
            if replay_local_key_value is not None:
                local_history_key, local_history_value = replay_local_key_value
                if local_history_key.shape[-2]:
                    local_key = torch.cat((local_history_key, key), dim=-2)
                    local_value = torch.cat((local_history_value, value), dim=-2)
                else:
                    local_key, local_value = key, value
            elif cache is not None:
                local_key, local_value = cache.update_local(
                    self.layer_idx, pass_index, key, value
                )
            else:
                local_key, local_value = key, value
            global_mask = self._global_mask(
                attention_mask,
                global_key.shape[-2],
                query_length,
                query_offset,
                query.dtype,
            )
            local_mask, local_sdpa_mask = local_attn_masks(
                global_mask,
                explicit_additive=attention_mask_explicit,
                query_offset=query_offset,
                query_length=query_length,
                local_length=local_key.shape[-2],
                window=self.config.loop_window_size,
                query_dtype=query.dtype,
                device=query.device,
            )
            gate = self.query_gate(query)
            context, weights = mix_loop_attn(
                query,
                global_key,
                global_value,
                global_mask,
                local_key,
                local_value,
                local_mask,
                gate,
                scaling=self.scaling,
                backend=backend,
                dropout=self.config.attention_dropout,
                training=self.training,
                explicit_additive=attention_mask_explicit,
                local_sdpa_mask=local_sdpa_mask,
                output_attentions=output_attentions,
            )
        context = context.transpose(1, 2).reshape(hidden_states.shape[0], hidden_states.shape[1], -1)
        return self.out(context), weights if output_attentions else None


class _MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act = ACT2FN[config.hidden_act]

    def forward(self, hidden):
        return self.down(self.act(self.gate(hidden)) * self.up(hidden))


class IQuestLoopCoderDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = IQuestLoopCoderAttn(config, layer_idx)
        self.post_attn_layernorm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = _MLP(config)

    # Loop passes share mutable histories across physical layers, so the model
    # checkpoints the complete loop instead of individual decoder layers.
    @property
    def gradient_checkpointing(self):
        return False

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, value):
        del value

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_embeddings=None,
        cache=None,
        pass_index=0,
        query_offset=0,
        replay_global_key_value=None,
        replay_local_key_value=None,
        attention_mask_explicit=False,
        output_attentions=False,
        use_cache=None,
        **kwargs,
    ):
        del use_cache, kwargs
        residual = hidden_states
        attended, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            cache=cache,
            pass_index=pass_index,
            query_offset=query_offset,
            replay_global_key_value=replay_global_key_value,
            replay_local_key_value=replay_local_key_value,
            attention_mask_explicit=attention_mask_explicit,
            output_attentions=output_attentions,
        )
        hidden_states = residual + attended
        return hidden_states + self.mlp(self.post_attn_layernorm(hidden_states))


class IQuestLoopCoderModelBase(TypedModelBase):
    config_class = IQuestLoopCoderConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    attn_features = SDPA
    no_split_modules = ["IQuestLoopCoderDecoderLayer"]
    _tied_weights_keys = {}

    @property
    def loop_num(self):
        return self.config.loop_num

    @property
    def loop_geometry(self):
        return loop_geometry_from_config(self.config)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, QueryGate):
            init.zeros_(module.weight)
            init.zeros_(module.bias)
        elif isinstance(module, _RMSNorm):
            init.ones_(module.weight)


def _validate_inputs(input_ids, inputs_embeds, config):
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids and inputs_embeds")
    if input_ids is not None:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a nonempty B x T integer matrix")
        if input_ids.is_floating_point() or input_ids.dtype == torch.bool:
            raise ValueError("input_ids must contain integers")
        if input_ids.numel() and (
            int(input_ids.min()) < 0 or int(input_ids.max()) >= config.vocab
        ):
            raise ValueError("input_ids contain a token outside the model vocabulary")
        return input_ids.shape
    if inputs_embeds.ndim != 3 or inputs_embeds.shape[1] == 0 or inputs_embeds.shape[-1] != config.hidden_size:
        raise ValueError("inputs_embeds must be a nonempty B x T x hidden_size tensor")
    if not inputs_embeds.is_floating_point():
        raise ValueError("inputs_embeds must be floating point")
    return inputs_embeds.shape[:2]


def _normalize_position_ids(position_ids, batch, length, past, device):
    if position_ids is None:
        return torch.arange(past, past + length, device=device).unsqueeze(0)
    if not torch.is_tensor(position_ids) or position_ids.ndim not in (1, 2):
        raise ValueError("position_ids must be one or two dimensional")
    if position_ids.ndim == 1:
        position_ids = position_ids.unsqueeze(0)
    if position_ids.shape[0] not in (1, batch) or position_ids.shape[1] != length:
        raise ValueError("position_ids must cover the current sequence and batch")
    if position_ids.is_floating_point() or position_ids.dtype == torch.bool:
        raise ValueError("position_ids must contain integers")
    if position_ids.numel() and int(position_ids.min()) < 0:
        raise ValueError("position_ids must be nonnegative")
    return position_ids.to(device=device)


class IQuestLoopCoderModel(IQuestLoopCoderModelBase):
    _can_record_outputs = {
        "hidden_states": IQuestLoopCoderDecoderLayer,
        "attentions": OutputRecorder(IQuestLoopCoderAttn, index=1),
    }

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, config.pad_token_id
        )
        self.layers = nn.ModuleList(
            IQuestLoopCoderDecoderLayer(config, index)
            for index in range(config.layers_hidden)
        )
        self.norm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_emb(
            torch.empty(0, dtype=dtype, device=position_ids.device),
            position_ids,
        )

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
        output_attentions=None,
        **kwargs,
    ):
        del kwargs
        if output_attentions is None:
            output_attentions = self.config.output_attentions
        shape = _validate_inputs(input_ids, inputs_embeds, self.config)
        batch, length = shape
        supplied_cache = cache
        checkpointing = (
            self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        )
        if checkpointing and supplied_cache is not None:
            raise ValueError("Gradient checkpointing does not accept a supplied cache")
        if checkpointing:
            cache = None
        if cache is not None:
            if not isinstance(cache, IQuestLoopCoderCache):
                raise TypeError("IQuestLoopCoder requires IQuestLoopCoderCache")
            cache.validate_config(self.config)
        if use_cache is None:
            use_cache = bool(self.config.use_cache)
        return_cache = None
        if use_cache and cache is None and not checkpointing:
            cache = IQuestLoopCoderCache(self.config)
        if cache is not None and use_cache:
            return_cache = cache
        if cache is None and not checkpointing and self.config.loop_num > 1:
            cache = IQuestLoopCoderCache(self.config)
        past = cache.get_seq_length() if cache is not None and not checkpointing else 0
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        position_ids = _normalize_position_ids(
            position_ids, batch, length, past, hidden.device
        )
        cos, sin = self.rotary_embeddings(position_ids, hidden.dtype)
        position_embeddings = (cos, sin)
        attention_mask_explicit = is_additive_attn_mask(attention_mask)
        attention_mask = prepare_attn_mask(
            self.loop_geometry.attn_heads,
            attention_mask,
            position_ids,
            past,
            length,
            batch,
            hidden.device,
            hidden.dtype,
        )
        if checkpointing:
            def run_loop(loop_hidden):
                loop_cache = (
                    IQuestLoopCoderCache(self.config)
                    if self.config.loop_num > 1
                    else None
                )
                for pass_index in range(self.config.loop_num):
                    for layer in self.layers:
                        loop_hidden = layer(
                            loop_hidden,
                            attention_mask=attention_mask,
                            position_embeddings=position_embeddings,
                            cache=loop_cache,
                            pass_index=pass_index,
                            query_offset=0,
                            attention_mask_explicit=attention_mask_explicit,
                            output_attentions=output_attentions,
                        )
                return loop_hidden

            hidden = self.norm(self._gradient_checkpointing_func(run_loop, hidden))
        else:
            snapshot = cache.snapshot() if cache is not None else None
            try:
                for pass_index in range(self.config.loop_num):
                    for layer in self.layers:
                        hidden = layer(
                            hidden,
                            attention_mask=attention_mask,
                            position_embeddings=position_embeddings,
                            cache=cache,
                            pass_index=pass_index,
                            query_offset=past,
                            attention_mask_explicit=attention_mask_explicit,
                            output_attentions=output_attentions,
                        )
                hidden = self.norm(hidden)
            except BaseException:
                if cache is not None and snapshot is not None:
                    cache.restore(snapshot)
                raise
        return BaseModelOutputWithPast(last_hidden_state=hidden, cache=return_cache)


class IQuestLoopCoderForCausalLM(IQuestLoopCoderModelBase, GenerationMixin):
    cache_traits = MODEL_DYNAMIC_CACHE
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {}

    def __init__(self, config):
        super().__init__(config)
        self.model = IQuestLoopCoderModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = inherit_module_node(self.lm_head, value)

    def rotary_embeddings(self, position_ids, dtype):
        return self.model.rotary_embeddings(position_ids, dtype)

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
        supplied_cache = cache
        snapshot = (
            supplied_cache.snapshot()
            if isinstance(supplied_cache, IQuestLoopCoderCache)
            else None
        )
        try:
            features = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                return_dict=True,
                **kwargs,
            )
            hidden = features.last_hidden_state
            if isinstance(logits_to_keep, int):
                if logits_to_keep < 0:
                    raise ValueError("logits_to_keep must be nonnegative")
                selected = hidden if logits_to_keep == 0 else hidden[:, -logits_to_keep:, :]
            elif isinstance(logits_to_keep, torch.Tensor):
                if logits_to_keep.dtype not in (
                    torch.bool,
                    torch.int8,
                    torch.int16,
                    torch.int32,
                    torch.int64,
                ):
                    raise TypeError("logits_to_keep indices must be boolean or integer")
                selected = slice_logits_to_keep(hidden, logits_to_keep)
            else:
                raise TypeError("logits_to_keep must be an integer or tensor of indices")
            logits = self.lm_head(selected).float()
            loss = None
            if labels is not None:
                loss = self.loss_function(
                    logits=logits,
                    labels=labels,
                    vocab_size=self.config.vocab,
                    **kwargs,
                )
            return CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                cache=features.cache,
                hidden_states=features.hidden_states,
                attentions=features.attentions,
            )
        except BaseException:
            if snapshot is not None:
                supplied_cache.restore(snapshot)
            raise

    def _prepare_cache_for_generation(
        self,
        generation_config,
        model_kwargs,
        generation_mode,
        batch_size,
        max_cache_length,
    ):
        del generation_mode, batch_size, max_cache_length
        if generation_config.use_cache is False:
            return
        cache = model_kwargs.get("cache")
        if cache is not None:
            if generation_config.cache_implementation is not None:
                raise ValueError("Pass only one of cache and cache_implementation")
            if not isinstance(cache, IQuestLoopCoderCache):
                raise ValueError("IQuestLoopCoder generation requires IQuestLoopCoderCache")
            cache.validate_config(self.config)
            cache._is_user_defined = True
            if generation_config.is_assistant:
                cache.activate_past_recording(
                    recurrent_states_to_keep=generation_config.num_assistant_tokens
                )
            return
        if generation_config.cache_implementation not in (None, "dynamic"):
            raise ValueError("IQuestLoopCoder generation requires the dynamic loop cache")
        cache = IQuestLoopCoderCache(self.config)
        if generation_config.is_assistant:
            cache.activate_past_recording(
                recurrent_states_to_keep=generation_config.num_assistant_tokens
            )
        model_kwargs["cache"] = cache

    @wraps(GenerationMixin._assisted_decoding)
    def _assisted_decoding(self, *args, **kwargs):
        cache = kwargs.get("cache")
        if not isinstance(cache, IQuestLoopCoderCache) or cache.is_recording_past():
            return super()._assisted_decoding(*args, **kwargs)
        try:
            return super()._assisted_decoding(*args, **kwargs)
        finally:
            cache.stop_recording()


IQuestLoopForCausalLM = IQuestLoopCoderForCausalLM


__all__ = [
    "IQuestLoopCoderAttn",
    "IQuestLoopCoderDecoderLayer",
    "IQuestLoopCoderForCausalLM",
    "IQuestLoopCoderModel",
    "IQuestLoopCoderModelBase",
    "IQuestLoopForCausalLM",
    "QueryGate",
]
