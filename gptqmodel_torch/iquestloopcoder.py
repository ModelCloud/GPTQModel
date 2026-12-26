# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone PyTorch IQuest looped Coder decoder."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn

from .activations import ACT2FN
from .checkpoint import rename_checkpoint_keys
from .checkpoint_keys import iquestloopcoder_checkpoint_key_for_load
from .iquestloopcoder_ops import (
    IQuestLoopGeometry,
    LoopCache,
    attention_context,
    is_additive_attention_mask,
    local_attention_masks,
    mix_loop_attention,
    prepare_attention_mask,
    rotate_qk,
    split_heads,
)
from .llama import _StandaloneDecoder, packed_linear
from .llama_layers import LlamaRMSNorm
from .model_nodes import describe_text_model
from .outputs import DecoderOutput


class _QueryGate(nn.Module):
    def __init__(self, heads, head_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(heads, head_dim))
        self.bias = nn.Parameter(torch.zeros(heads))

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


class _IQuestAttention(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.config = config
        self.index = index
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.scaling = head_dim**-0.5
        width = config["hidden_size"]
        kv_width = kv_heads * head_dim
        linear = partial(packed_linear, config, group_size=group)
        self.q = linear(width, width, bias=False)
        self.k = linear(width, kv_width, bias=False)
        self.v = linear(width, kv_width, bias=False)
        self.out = linear(width, width, bias=False)
        self.query_gate = _QueryGate(heads, head_dim)
        self.backend = config.get("_attn_implementation", "eager")
        if self.backend is None:
            self.backend = "eager"
        self.window = config["loop_window_size"]
        self.attention_dropout = config.get("attention_dropout", 0.0)

    def _global_mask(self, attention_mask, key_length, query_length, query_offset, dtype):
        if attention_mask is not None:
            return attention_mask
        return _default_causal_mask(query_length, key_length, query_offset, dtype, self.query_gate.weight.device)

    def forward(
        self,
        hidden,
        position_embeddings,
        attention_mask=None,
        cache=None,
        pass_index=0,
        query_offset=0,
        attention_mask_explicit=False,
        replay_global_key_value=None,
        replay_local_key_value=None,
    ):
        query = split_heads(self.q(hidden), self.head_dim).transpose(1, 2)
        key = split_heads(self.k(hidden), self.head_dim).transpose(1, 2)
        value = split_heads(self.v(hidden), self.head_dim).transpose(1, 2)
        query, key = rotate_qk(query, key, *position_embeddings)
        query_length = query.shape[-2]
        if pass_index == 0:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                global_key, global_value = cache.update_global(self.index, key, value)
            else:
                global_key, global_value = key, value
            global_mask = self._global_mask(
                attention_mask, global_key.shape[-2], query_length, query_offset, query.dtype
            )
            context, _ = attention_context(
                query,
                global_key,
                global_value,
                global_mask,
                scaling=self.scaling,
                backend=self.backend,
                dropout=self.attention_dropout,
                training=self.training,
                explicit_additive=attention_mask_explicit,
            )
        else:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                pair = cache.global_key_value(self.index)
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
                local_key, local_value = cache.update_local(self.index, pass_index, key, value)
            else:
                local_key, local_value = key, value
            global_mask = self._global_mask(
                attention_mask, global_key.shape[-2], query_length, query_offset, query.dtype
            )
            local_mask, local_sdpa_mask = local_attention_masks(
                global_mask,
                explicit_additive=attention_mask_explicit,
                query_offset=query_offset,
                query_length=query_length,
                local_length=local_key.shape[-2],
                window=self.window,
                query_dtype=query.dtype,
                device=query.device,
            )
            context, _ = mix_loop_attention(
                query,
                global_key,
                global_value,
                global_mask,
                local_key,
                local_value,
                local_mask,
                self.query_gate(query),
                scaling=self.scaling,
                backend=self.backend,
                dropout=self.attention_dropout,
                training=self.training,
                explicit_additive=attention_mask_explicit,
                local_sdpa_mask=local_sdpa_mask,
            )
        context = context.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], -1)
        return self.out(context)


class _IQuestMLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width = config["hidden_size"]
        intermediate = config["intermediate_size"]
        linear = partial(packed_linear, config, group_size=group)
        self.gate = linear(width, intermediate, bias=False)
        self.up = linear(width, intermediate, bias=False)
        self.down = linear(intermediate, width, bias=False)
        self.act = ACT2FN[config.get("hidden_act", "silu")]

    def forward(self, hidden):
        return self.down(self.act(self.gate(hidden)) * self.up(hidden))


class _IQuestLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.layer_idx = index
        self.input_layernorm = LlamaRMSNorm(
            config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        )
        self.self_attn = _IQuestAttention(config, index, heads, kv_heads, head_dim, group)
        self.post_attention_layernorm = LlamaRMSNorm(
            config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        )
        self.mlp = _IQuestMLP(config, group)

    def forward(
        self,
        hidden,
        position_embeddings,
        attention_mask=None,
        cache=None,
        pass_index=0,
        query_offset=0,
        attention_mask_explicit=False,
        replay_global_key_value=None,
        replay_local_key_value=None,
    ):
        residual = hidden
        attended = self.self_attn(
            self.input_layernorm(hidden),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            pass_index=pass_index,
            query_offset=query_offset,
            attention_mask_explicit=attention_mask_explicit,
            replay_global_key_value=replay_global_key_value,
            replay_local_key_value=replay_local_key_value,
        )
        hidden = residual + attended
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class StandaloneIQuestLoopCoder(_StandaloneDecoder):
    family = "iquestloopcoder"
    layer_class = _IQuestLayer
    dense_projections = False

    def __init__(self, config):
        config = {"rms_norm_eps": 1e-5, "loop_num": 2, "loop_window_size": 64, **config}
        self.dense_projections = config.get("quantization_config") is None
        super().__init__(config)
        attention = self.text_backbone.layers[0].self_attn
        self.loop_geometry = IQuestLoopGeometry(
            layers=config["layers_hidden"],
            passes=config["loop_num"],
            window=config["loop_window_size"],
            heads=attention.heads,
            kv_heads=attention.kv_heads,
            head_dim=attention.head_dim,
        )
        describe_text_model(self)

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_keys(index, iquestloopcoder_checkpoint_key_for_load, "IQuest Loop Coder")

    @property
    def loop_num(self):
        return self.loop_geometry.passes

    def project_logits(self, hidden):
        return self.lm_head(hidden).float()

    def continuous_dispatch(self, **kwargs):
        del kwargs
        raise NotImplementedError("IQuest looped Coder does not support continuous dispatch")

    def continuous_batcher(self, **kwargs):
        del kwargs
        raise NotImplementedError("IQuest looped Coder does not support continuous batching")

    def _normalize_positions(self, position_ids, batch, length, past, device):
        if position_ids is None:
            return torch.arange(past, past + length, device=device).unsqueeze(0)
        if not torch.is_tensor(position_ids) or position_ids.ndim not in (1, 2):
            raise ValueError("position_ids must be one or two dimensional")
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        if position_ids.shape[0] not in (1, batch) or position_ids.shape[1] != length:
            raise ValueError("position_ids must match the current sequence and batch")
        if position_ids.is_floating_point() or position_ids.dtype == torch.bool:
            raise ValueError("position_ids must contain integers")
        if position_ids.numel() and int(position_ids.min()) < 0:
            raise ValueError("position_ids must be nonnegative")
        return position_ids.to(device=device)

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
        **layer_inputs,
    ):
        del layer_inputs
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            if input_ids.ndim != 2 or not input_ids.size(1):
                raise ValueError("input_ids must be a nonempty matrix of token IDs")
            if input_ids.is_floating_point() or input_ids.dtype == torch.bool:
                raise ValueError("input_ids must contain integers")
            vocab = self.config["vocab"]
            if input_ids.numel() and (int(input_ids.min()) < 0 or int(input_ids.max()) >= vocab):
                raise ValueError("input_ids contain a token outside the model vocabulary")
            hidden = self.embed(input_ids)
        else:
            if (
                inputs_embeds.ndim != 3
                or not inputs_embeds.size(1)
                or inputs_embeds.size(-1) != self.config["hidden_size"]
            ):
                raise ValueError("inputs_embeds must be a nonempty B x T x hidden tensor")
            if not inputs_embeds.is_floating_point():
                raise ValueError("inputs_embeds must be floating point")
            hidden = inputs_embeds
        batch, length = hidden.shape[:2]
        if cache is not None:
            if not isinstance(cache, LoopCache):
                raise TypeError("StandaloneIQuestLoopCoder requires LoopCache")
            cache.validate_geometry(self.loop_geometry)
        if use_cache and cache is None:
            cache = LoopCache(self.loop_geometry, expose_empty_local=True)
        if cache is None and self.loop_geometry.passes > 1:
            cache = LoopCache(self.loop_geometry, expose_empty_local=True)
        snapshot = cache.snapshot() if cache is not None else None
        try:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = self._normalize_positions(position_ids, batch, length, past, hidden.device)
            hidden = self.prepare_embeddings(hidden)
            hidden = self.add_position_embeddings(hidden, position_ids)
            rotations = self.rotary_embeddings(position_ids, hidden.dtype)
            attention_mask_explicit = is_additive_attention_mask(attention_mask)
            mask = prepare_attention_mask(
                self.loop_geometry.heads,
                attention_mask,
                position_ids,
                past,
                length,
                batch,
                hidden.device,
                hidden.dtype,
            )
            layers = self.text_backbone.layers
            for pass_index in range(self.loop_geometry.passes):
                for layer in layers:
                    hidden = layer(
                        hidden,
                        position_embeddings=rotations,
                        attention_mask=mask,
                        cache=cache,
                        pass_index=pass_index,
                        query_offset=past,
                        attention_mask_explicit=attention_mask_explicit,
                    )
            logits = self.project_logits(self.text_backbone.norm(hidden))
        except BaseException:
            if cache is not None and snapshot is not None:
                cache.restore(snapshot)
            raise
        return DecoderOutput(logits, cache if use_cache else None)


__all__ = ["StandaloneIQuestLoopCoder"]
