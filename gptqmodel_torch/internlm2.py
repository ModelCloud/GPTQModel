# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed dense InternLM, InternLM2 and InternLM2.5 decoders."""

from copy import copy

import torch
from torch import nn

from .dense_decoder_config import internlm2_config
from .llama import (
    _MLP,
    _AppendCache,
    _Attention,
    _dynamic_ntk_frequencies,
    _Layer,
    _positive_float,
    _positive_int,
    _RMSNorm,
    _ScaledRotaryDecoder,
    _StandaloneDecoder,
    packed_linear,
)
from .nn import apply_rotary, rotary_cos_sin


class _InternLMCache(_AppendCache):
    def __init__(self, windows):
        super().__init__(windows)
        self.positions = None

    def append_positions(self, current):
        if self.positions is not None:
            batch = max(self.positions.size(0), current.size(0))
            current = torch.cat((self.positions.expand(batch, -1), current.expand(batch, -1)), dim=-1)
        self.positions = current
        return current


class _RawKeyAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.rotary_emb = nn.Module()
        theta = config["rotary"]["base"]
        exponent = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        self.rotary_emb.register_buffer("inv_freq", theta ** -exponent)

    def position_and_cache(self, q, k, v, rotations, cache, *, cache_slot=None):
        queries, keys, dynamic, lengths, original_length = rotations
        # Each new sequence length can change the NTK frequencies. Preserve
        # raw keys so every visible position uses this step's rotary base.
        k, v = self.cached_kv(cache, k, v, rotations, cache_slot)
        inverse = self.rotary_emb.inv_freq
        if dynamic is not None:
            inverse = torch.where(lengths > original_length, dynamic, inverse)
        q_cos, q_sin = rotary_cos_sin(queries, inverse, q.dtype)
        k_cos, k_sin = rotary_cos_sin(keys, inverse, k.dtype)
        return (
            apply_rotary(q, q_cos.unsqueeze(1), q_sin.unsqueeze(1)),
            apply_rotary(k, k_cos.unsqueeze(1), k_sin.unsqueeze(1)),
            v,
        )


class _InternLMLayer(_Layer):
    attention_class = _RawKeyAttention


class StandaloneInternLM(_StandaloneDecoder):
    family = "internlm"
    layer_class = _InternLMLayer
    cache_class = _InternLMCache

    def __init__(self, config):
        bias = config.get("bias", True)
        rotary = config.get("rotary", {"type": "dynamic", "base": 10000})
        if type(bias) is not bool or config.get("attention_bias", bias) != bias:
            raise ValueError("InternLM requires a consistent boolean attention bias")
        if config.get("sliding_window") is not None or config.get("mlp_bias"):
            raise ValueError("InternLM requires full attention and bias-free MLP projections")
        if not isinstance(rotary, dict) or rotary.get("type") not in ("origin", "dynamic"):
            raise ValueError("InternLM rotary type must be origin or dynamic")
        self.rotary_base = _positive_float(rotary.get("base"), "InternLM rotary base")
        self.rotary_factor = _positive_float(rotary.get("scaling_factor", 1.0), "InternLM rotary factor")
        # Prefill must see the full prompt length to select its rotary base.
        self.dispatch_full_prefill = self.dynamic_rotary = rotary["type"] == "dynamic"
        self.original_length = _positive_int(config.get("max_position_embeddings", 2048), "max_position_embeddings")
        super().__init__({**config, "attention_bias": bias, "rotary": {**rotary, "base": self.rotary_base}})
        heads = config["attention_heads"]
        if self.head_dim < 4 or self.head_dim * heads != config["hidden_size"]:
            raise ValueError("InternLM requires an even head dimension of at least four that divides hidden_size")
        if config.get("key_value_heads") not in (None, heads):
            raise ValueError("InternLM requires one key/value head per attention head")

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, **inputs):
        staged = cache
        if isinstance(cache, _InternLMCache):
            # Cache appends replace the tensors, so only the layer mapping
            # needs to be copied to keep an unsuccessful step retryable.
            staged = copy(cache)
            staged.layers = cache.layers.copy()
        output = super().forward(input_ids, position_ids, attention_mask, staged, use_cache, **inputs)
        if staged is not cache:
            cache.positions = staged.positions
            cache.layers = staged.layers
            cache.seen = staged.seen
            output.cache = cache
        return output

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_embeddings_for_step(position_ids, dtype, None)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        if getattr(cache, "is_paged_dispatch_cache", False):
            past = [request.position for request in cache.requests]
            key_ids = torch.arange(max(past) + position_ids.size(-1), device=position_ids.device)[None]
            lengths = torch.tensor(past, device=position_ids.device) + position_ids.size(-1)
            lengths = lengths[:, None, None]
        else:
            key_ids = position_ids if cache is None else cache.append_positions(position_ids)
            lengths = torch.as_tensor(key_ids.size(-1), device=position_ids.device)
        frequencies = None
        if self.dynamic_rotary:
            frequencies = _dynamic_ntk_frequencies(
                position_ids, self.head_dim, self.rotary_base, self.rotary_factor, self.original_length, lengths,
            )
        return position_ids, key_ids, frequencies, lengths, self.original_length

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()


class _InternAttention(_Attention):
    output_projection_name = "out"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.index = index
        self.head_dim = head_dim
        self.kv_heads = kv_heads
        self.repeats = heads // kv_heads
        self.per_head_qk_norm = False
        self.scale = None
        width = config["hidden_size"]
        self.fused_qkv = packed_linear(config, width, (heads + 2 * kv_heads) * head_dim, group, config["bias"])
        self.out = packed_linear(config, width, width, group, config["bias"])

    def project_qkv(self, x):
        # Each KV group stores all its query heads followed by its own key and value.
        fused = self.fused_qkv(x).reshape(*x.shape[:2], self.kv_heads, self.repeats + 2, self.head_dim)
        query, key, value = fused.split((self.repeats, 1, 1), dim=-2)
        return query.flatten(2), key.flatten(2), value.flatten(2)


class _InternLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = _InternAttention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _MLP(config, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _RMSNorm(width, eps)
        self.ffn_norm = _RMSNorm(width, eps)

    def forward(self, x, rotations, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        return x + self.mlp(self.ffn_norm(x))


class StandaloneInternLM2(_ScaledRotaryDecoder):
    family = "internlm2"
    layer_class = _InternLayer
    token_embedding_name = "token_embedding"
    lm_projection_name = "output"
    tied_embedding_key = "model.token_embedding.weight"
    tied_head_key = "output.weight"

    @staticmethod
    def checkpoint_export_key(name):
        """Emit the published ``wqkv``/``wo``/``w1``/``w3``/``w2`` leaves."""
        return (
            name.replace(".token_embedding.", ".tok_embeddings.")
            .replace(".input_layernorm.", ".attention_norm.")
            .replace(".attention.qkv.", ".attention.wqkv.")
            .replace(".attention.out.", ".attention.wo.")
            .replace(".feed_forward.gate.", ".feed_forward.w1.")
            .replace(".feed_forward.up.", ".feed_forward.w3.")
            .replace(".feed_forward.down.", ".feed_forward.w2.")
        )

    def __init__(self, config):
        config = internlm2_config(config)
        super().__init__(config)
        if self.head_dim * config["attention_heads"] != config["hidden_size"]:
            raise ValueError("InternLM2 head dimensions must cover hidden_size")
        if self.rope["type"] not in ("linear", "dynamic", "default"):
            raise ValueError("Unsupported InternLM2 rotary scaling")

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()
