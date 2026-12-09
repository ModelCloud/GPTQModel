# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Brumby decoding with bounded degree-2 retention state."""

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .hybrid_decoder import _HybridCache
from .llama import _Attention, _Layer, _rotary_inv_freq, _ScaledRotaryDecoder
from .model_config import _positive_int
from .power_retention import PowerRetentionState, exponential_retention, power_retention


_TAIL = ("keys", "values", "gates", "valid")
_SUMMARY = ("state", "normalizer")


class _BrumbyAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.g_proj = nn.Linear(config["hidden_size"], kv_heads, bias=config.get("attention_bias", False))
        self.scale = head_dim**-0.5
        self.exponential = config["use_exp"]
        self.chunk_size = config["chunk_size"]
        self.dropout = config.get("attention_dropout", 0.0)

    def attend(self, q, k, v, mask):
        return exponential_retention(q, k, v, mask, self.scale, self.dropout if self.training else 0.0)

    def _retention_inputs(self, x, rotations, padding):
        q, k, v = self.project_heads(x)
        q, k = self.position_qk(q, k, rotations)
        gates = F.logsigmoid(self.g_proj(x).float()).transpose(1, 2)
        valid = x.new_ones(x.shape[:2], dtype=torch.bool) if padding is None else padding
        return q, k, v, gates * valid[:, None], valid

    def forward(self, x, rotations, mask, cache, *, padding=None):
        if self.exponential:
            return super().forward(x, rotations, mask, cache)
        q, k, v, gates, valid = self._retention_inputs(x, rotations, padding)
        state = PowerRetentionState()
        paged_history = getattr(cache, "is_paged_dispatch_cache", False) and self.chunk_size is None
        prior = {}
        if cache is not None:
            if paged_history:
                # Use the scheduler's KV pages for exact unbounded history.
                seen = cache.get_seq_length()
                history_k, history_v = cache.update(k, v, self.index)
                history_gate, history_valid = cache.update(gates[..., None], valid[:, None, :, None], ("brumby", self.index))
                if seen:
                    state.keys, state.values = history_k[:, :, :seen], history_v[:, :, :seen]
                    state.gates, state.valid = history_gate[:, :, :seen, 0], history_valid[:, 0, :seen, 0]
            else:
                read = getattr(cache, "read_immutable_recurrent_state", cache.get_recurrent_state)
                prior = {name: read((self.index, name)) for name in (*_TAIL, *_SUMMARY)}
                state = PowerRetentionState(**prior)
        context = power_retention(q, k, v, gates, valid, state, self.chunk_size, self.scale)
        for name, previous in prior.items():
            value = getattr(state, name)
            if value is not previous:
                cache.update_recurrent_state(value, (self.index, name))
        return self.project_output(context.transpose(1, 2).reshape(*x.shape[:2], -1))


class _BrumbyLayer(_Layer):
    attention_class = _BrumbyAttention


class StandaloneBrumby(_ScaledRotaryDecoder):
    family = "brumby"
    layer_class = _BrumbyLayer
    cache_class = _HybridCache
    dispatch_model_masks = True

    def __init__(self, config):
        settings = {
            "vocab_size": 151936, "hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 40,
            "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128, "max_window_layers": 40,
            "max_position_embeddings": 32768, "p": 2, "chunk_size": 512, "use_exp": False, **config,
        }
        if type(settings["p"]) is not int or settings["p"] != 2 or type(settings["use_exp"]) is not bool:
            raise ValueError("Brumby requires degree-2 power retention or exponential attention")
        if settings["chunk_size"] is not None:
            _positive_int(settings["chunk_size"], "chunk_size")
        if settings.get("mlp_bias", False):
            raise ValueError("Brumby requires a bias-free MLP")
        if settings.get("layer_types") == []:
            settings["layer_types"] = None
        if not settings["use_exp"]:
            settings["use_sliding_window"] = False
        super().__init__(settings)

    def normalize_checkpoint_index(self, index):
        name = "model.rotary_emb.inv_freq"
        ref = index.refs.get(name)
        if ref is None:
            return index
        # Earlier packed exports also serialized this config-derived table.
        expected = _rotary_inv_freq(self.head_dim, self.rope, "cpu")
        if self.rope["type"] == "linear":
            expected = expected / self.rope["factor"]
        if ref.shape != expected.shape or ref.dtype != expected.dtype or not torch.equal(ref.load(), expected):
            raise ValueError(f"{name} does not match the configured Brumby rotary frequencies")
        return CheckpointIndexView({key: weight for key, weight in index.refs.items() if key != name})

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *, inputs_embeds=None):
        if cache is not None and not use_cache:
            raise ValueError("A Brumby cache requires use_cache=True")
        padding = None
        if attention_mask is not None:
            inputs = input_ids if inputs_embeds is None else inputs_embeds
            if inputs is None or inputs.ndim < 2 or not inputs.size(1):
                raise ValueError("Expected a nonempty Brumby input sequence")
            batch, length = inputs.shape[:2]
            past = cache.get_seq_length() if cache is not None else 0
            if attention_mask.shape != (batch, past + length):
                raise ValueError("Brumby attention_mask must cover the current and all cached tokens")
            attention_mask = attention_mask.to(inputs.device, dtype=torch.bool)
            padding = attention_mask[:, -length:]
            if position_ids is None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min_(0)[:, -length:]
        snapshot = None
        if isinstance(cache, _HybridCache):
            snapshot = cache.seen, cache.layers.copy(), cache.recurrent.copy()
        try:
            return super().forward(
                input_ids,
                position_ids,
                attention_mask,
                cache,
                use_cache,
                inputs_embeds=inputs_embeds,
                padding=padding,
            )
        except Exception:
            if snapshot is not None:
                cache.seen, cache.layers, cache.recurrent = snapshot
            raise

    def full_attention_mask(self, mask, offset, timeline, hidden):
        if self.config["use_exp"]:
            return super().full_attention_mask(mask, offset, timeline, hidden)
        # Power retention applies its own causal and padding masks blockwise.
        return None

    def run_layers(self, x, input_ids, rotations, masks, cache, *, padding=None):
        start = cache.get_seq_length() if isinstance(cache, _HybridCache) else None
        for layer, window in zip(self.text_backbone.layers, self.layer_windows, strict=True):
            x = layer(x, rotations, masks[window], cache, padding=padding)
        if start is not None:
            cache.seen = start + x.size(1)
        return x

    def _dispatch_settings(self, **kwargs):
        settings = super()._dispatch_settings(**kwargs)
        chunk = self.config["chunk_size"]
        if not self.config["use_exp"] and chunk is not None:
            # A summary per prefix would retain degree-2 state for every layer.
            settings["max_prefix_position"] = chunk - 1
        return settings
