# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Nemotron-NAS packed blocks and request-private sink-window state."""

import copy
import math

import torch
from torch import nn

from .attention import eager_gqa
from .deci_sink import nas_attention_mask, shifted_update
from .llama import _MLP, _AppendCache, _Attention, _positive_int, _RMSNorm, _ScaledRotaryDecoder, packed_linear
from .outputs import DecoderOutput


class _NASAttention(_Attention):
    def __init__(self, config, index, part, head_dim, group):
        heads = config["num_attention_heads"]
        repeat = _positive_int(part.get("n_heads_in_group"), "n_heads_in_group")
        if heads % repeat:
            raise ValueError("n_heads_in_group must divide num_attention_heads")
        super().__init__(config, index, heads, heads // repeat, head_dim, group)
        self.window = part.get("window_length")
        self.sinks = part.get("num_sink_tokens")
        self.unshifted = part.get("unshifted_sink", False)
        self.prefill_window = part.get("use_prefill_window_in_sink_attention", False)
        if self.window is not None and (
            type(self.window) is not int or self.window < 0 or self.window == 0 and not self.unshifted
        ):
            raise ValueError("Invalid NAS attention window_length")
        if self.sinks is not None and (
            self.window is None
            or type(self.sinks) is not int
            or self.sinks < 0
            or not self.unshifted
            and not 0 < self.sinks < self.window
        ):
            raise ValueError("Invalid NAS sink count for attention window")
        if self.unshifted and self.prefill_window:
            raise ValueError("Unshifted sinks cannot use a prefill window")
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
        width, eps = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        block = config["block_configs"][index]
        attn, ffn = block["attention"], block["ffn"]
        for part in (attn, ffn):
            if part.get("no_op") and part.get("replace_with_linear"):
                raise ValueError("A NAS subblock cannot be both no_op and linear")
        self.linear_attn = attn.get("replace_with_linear", False)
        if not attn.get("no_op"):
            self.input_layernorm = _RMSNorm(width, eps)
            self.self_attn = (
                _replacement(config, group, "linear_attn")
                if self.linear_attn
                else _NASAttention(config, index, attn, head_dim, group)
            )
        if not ffn.get("no_op"):
            self.post_attention_layernorm = _RMSNorm(width, eps)
            if ffn.get("replace_with_linear"):
                self.mlp = _replacement(config, group, "linear_mlp")
            else:
                mult = ffn.get("ffn_mult")
                if type(mult) not in (float, int) or not math.isfinite(mult) or mult <= 0:
                    raise ValueError("An active NAS FFN requires a positive ffn_mult")
                raw = int(2 * round(mult, 6) * width / 3)
                inner = ffn.get("intermediate_size") or ((raw + 255) // 256) * 256
                self.mlp = _MLP({**config, "intermediate_size": inner}, group)

    def forward(self, x, rotations, mask, cache):
        if hasattr(self, "self_attn"):
            n = self.input_layernorm(x)
            x = x + (self.self_attn(n) if self.linear_attn else self.self_attn(n, rotations, mask, cache))
        if hasattr(self, "mlp"):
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
        blocks = config.get("block_configs")
        if (
            not isinstance(blocks, list)
            or len(blocks) != config["num_hidden_layers"]
            or any(
                not isinstance(block, dict)
                or not all(isinstance(block.get(name), dict) for name in ("attention", "ffn"))
                for block in blocks
            )
        ):
            raise ValueError("NAS block_configs must declare attention and ffn for every layer")
        # NAS block widths are computed inside each layer; the public config can contain null global widths.
        super().__init__(
            {
                **config,
                "sliding_window": None,
                "intermediate_size": config["hidden_size"],
                "num_key_value_heads": config["num_attention_heads"],
            }
        )
        if self.head_dim * config["num_attention_heads"] != config["hidden_size"]:
            raise ValueError("DeciLM requires hidden_size to equal head_dim times num_attention_heads")
        self.config = dict(config)
        self.has_sinks = any(block["attention"].get("num_sink_tokens") is not None for block in blocks)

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
