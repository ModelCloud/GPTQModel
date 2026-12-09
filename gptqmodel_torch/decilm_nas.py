# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Nemotron-NAS packed blocks and request-private sink-window state."""

import copy

import torch
from torch import nn

from .attention import eager_gqa
from .deci_sink import nas_attention_mask, shifted_update
from .decilm_config import nas_config
from .llama import _MLP, _AppendCache, _Attention, _RMSNorm, _ScaledRotaryDecoder, packed_linear
from .outputs import DecoderOutput


class _NASAttention(_Attention):
    def __init__(self, config, index, part, head_dim, group):
        heads = config["num_attention_heads"]
        super().__init__(config, index, heads, part["num_key_value_heads"], head_dim, group)
        self.window = part["window_length"]
        self.sinks = part["num_sink_tokens"]
        self.unshifted = part["unshifted_sink"]
        self.prefill_window = part["use_prefill_window_in_sink_attention"]
        self.shifted = self.sinks is not None and not self.unshifted

    def update_kv(self, cache, k, v, rotations):
        if not self.shifted:
            return super().update_kv(cache, k, v, rotations)
        if getattr(cache, "is_paged_dispatch_cache", False):
            rows = []
            for i, req in enumerate(cache.requests):
                tables = tuple(table.expand(k.size(0), -1, -1, -1)[i : i + 1] for table in rotations)
                key = ("deci_sink", self.index)
                state = shifted_update(
                    req.model_state.get(key), k[i : i + 1], v[i : i + 1], tables, self.window, self.sinks
                )
                req.model_state[key] = state
                rows.append(state)
            return torch.cat([row[0] for row in rows]), torch.cat([row[1] for row in rows])
        state = shifted_update(cache.sinks.get(self.index), k, v, rotations, self.window, self.sinks)
        cache.sinks[self.index] = state
        return state[:2]

    def attend(self, q, k, v, mask):
        additive = nas_attention_mask(q, k, mask, self.window, self.sinks, self.unshifted, self.prefill_window)
        context, _ = eager_gqa(q, k, v, additive, self.head_dim**-0.5, self.repeats, 0.0, self.training)
        return context.transpose(1, 2)


def _replacement(config, group, name):
    width = config["hidden_size"]
    projection = nn.Sequential()
    projection.add_module(name, packed_linear(config, width, width, group, False))
    return projection


class _NASLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        block = config["block_configs"][index]
        attn, ffn = block["attention"], block["ffn"]
        self.linear_attn = attn["replace_with_linear"]
        self.use_attention = not attn["no_op"]
        if self.use_attention:
            self.input_layernorm = _RMSNorm(width, eps)
            self.self_attn = (
                _replacement(config, group, "linear_attn")
                if self.linear_attn
                else _NASAttention(config, index, attn, head_dim, group)
            )
        self.use_mlp = not ffn["no_op"]
        if self.use_mlp:
            self.post_attention_layernorm = _RMSNorm(width, eps)
            if ffn["replace_with_linear"]:
                self.mlp = _replacement(config, group, "linear_mlp")
            else:
                self.mlp = _MLP({**config, "intermediate_size": ffn["intermediate_size"]}, group)

    def forward(self, x, rotations, mask, cache):
        if self.use_attention:
            n = self.input_layernorm(x)
            x = x + (self.self_attn(n) if self.linear_attn else self.self_attn(n, rotations, mask, cache))
        if self.use_mlp:
            x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _NASCache(_AppendCache):
    def __init__(self, windows):
        super().__init__(windows, first_layer=-1)
        self.sinks = {}

    def get_seq_length(self, layer_idx=None):
        if layer_idx in (None, 0) or layer_idx in self.sinks:
            return self.seen
        return super().get_seq_length(layer_idx)

    def fork(self):
        result = copy.copy(self)
        result.layers = self.layers.copy()
        result.sinks = self.sinks.copy()
        return result


class StandaloneNemotronNAS(_ScaledRotaryDecoder):
    family = "nemotron-nas"
    layer_class = _NASLayer
    include_cache_length = True
    dispatch_model_masks = True

    def __init__(self, config):
        settings = nas_config(config)
        super().__init__(settings)
        if self.head_dim * config["num_attention_heads"] != config["hidden_size"]:
            raise ValueError("DeciLM requires hidden_size to equal head_dim times num_attention_heads")
        self.has_sinks = any(block["attention"].get("num_sink_tokens") is not None for block in settings["block_configs"])

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
    ):
        if getattr(cache, "is_paged_dispatch_cache", False):
            return super().forward(
                input_ids,
                position_ids,
                None,
                cache,
                use_cache,
                inputs_embeds=inputs_embeds,
                source_mask=attention_mask,
            )
        working = cache.fork() if cache is not None else None
        if working is None and use_cache:
            working = _NASCache(self.layer_windows)
        result = super().forward(
            input_ids, position_ids, None, working, use_cache, inputs_embeds=inputs_embeds, source_mask=attention_mask
        )
        if not use_cache:
            return DecoderOutput(result.logits, None)
        working.seen += result.logits.size(1)
        if cache is None:
            return result
        cache.layers, cache.sinks, cache.seen = working.layers, working.sinks, working.seen
        return DecoderOutput(result.logits, cache)

    def run_layers(self, x, input_ids, rotations, masks, cache, *, source_mask):
        # Sink layers consume the physical 2-D padding mask or the caller's additive mask directly.
        return super().run_layers(x, input_ids, rotations, {None: source_mask}, cache)

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()

    def continuous_dispatch(self, **kwargs):
        dispatch = super().continuous_dispatch(**kwargs)
        if self.has_sinks:
            dispatch.full_prefill = True
        return dispatch


class StandaloneDeciNAS(StandaloneNemotronNAS):
    family = "deci"
