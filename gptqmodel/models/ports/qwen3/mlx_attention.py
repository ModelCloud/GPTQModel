# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Generation-scoped SealKV attention for the MLX Qwen3 decoder."""

from copy import copy

import mlx.core as mx
from mlx import nn

from ....utils.sealkv_mlx_cache import SealKVMlxCache


class _SealKVAttention(nn.Module):
    def __init__(self, upstream):
        super().__init__()
        self.q, self.k, self.v = upstream.q_proj, upstream.k_proj, upstream.v_proj
        self.out = upstream.o_proj
        self.q_norm, self.k_norm = upstream.q_norm, upstream.k_norm
        self.rope = upstream.rope
        self.attention_heads = upstream.n_heads
        self.key_value_heads = upstream.n_kv_heads
        self.scale = upstream.scale
        # The original module shares these weights and supplies fallback behavior.
        object.__setattr__(self, "_upstream", upstream)

    def __call__(self, hidden, mask=None, cache=None):
        if (
            hidden.shape[1] != 1
            or mask is not None
            or not isinstance(cache, SealKVMlxCache)
            or not cache.can_attend_packed(self.attention_heads, self.key_value_heads, hidden.dtype)
        ):
            return self._upstream(hidden, mask, cache)

        batch = hidden.shape[0]
        q = self.q_norm(self.q(hidden).reshape(batch, 1, self.attention_heads, 128)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k(hidden).reshape(batch, 1, self.key_value_heads, 128)).transpose(0, 2, 1, 3)
        v = self.v(hidden).reshape(batch, 1, self.key_value_heads, 128).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=cache.offset)
        k = self.rope(k, offset=cache.offset)
        if q.dtype == k.dtype == v.dtype == cache.dtype:
            context = cache.attend_packed(q, k, v, self.scale)
        else:
            k, v = cache.update_and_fetch(k, v)
            context = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.out(context.reshape(batch, 1, self.attention_heads * 128))


def with_sealkv_attention(model, config):
    """Build a generation view with packed Qwen3 decode and shared weights."""
    packed = config.key_bits in (2, 3) and config.value_bits == 2
    if not packed and not config.balance_first_layer:
        return model
    from mlx_lm.models.qwen3 import Model

    if config.balance_first_layer and (type(model) is not Model or model.args.head_dim != 128):
        raise ValueError("SealKV QK-Balanced Rate requires an MLX Qwen3 model with head dimension 128")
    if type(model) is not Model or model.args.head_dim != 128:
        return model
    group = model.args.num_attention_heads // model.args.num_key_value_heads
    if group not in (1, 2, 4) and not config.balance_first_layer:
        return model
    layers = []
    for source in model.layers:
        layer = copy(source)
        attention = source.self_attn
        if config.balance_first_layer and not layers:
            attention = copy(attention)
            attention.q_norm = copy(attention.q_norm)
            attention.k_norm = copy(attention.k_norm)

            def pair_gain(weight):
                pair = weight.astype(mx.float32).reshape(2, -1)
                return mx.maximum(mx.sqrt(mx.mean(mx.square(pair), axis=0)), 1e-6)

            q, k = attention.q_norm.weight, attention.k_norm.weight
            scale = mx.sqrt(pair_gain(q) / pair_gain(k))
            scale = mx.tile(mx.clip(scale / mx.exp(mx.mean(mx.log(scale))), 0.5, 2), 2)
            attention.q_norm.weight = (q / scale).astype(q.dtype)
            attention.k_norm.weight = (k * scale).astype(k.dtype)
        layer.self_attn = _SealKVAttention(attention) if packed else attention
        layers.append(layer)
    decoder = copy(model.model)
    decoder.layers = layers
    view = copy(model)
    view.model = decoder
    return view
