# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mllama gated text cross-attention over projected image tiles."""

from .attention import image_attention_bias, split_heads


def cross_qkv(layer, hidden, states, cache):
    def heads(projected):
        return split_heads(projected.reshape(hidden.size(0), -1, projected.size(-1)), layer.head_dim).transpose(1, 2)

    q = layer.q_norm(heads(layer.q(hidden)))
    if states is None:
        entry = cache.layers[layer.layer_idx]
        return q, entry.keys, entry.values
    k = layer.k_norm(heads(layer.k(states)))
    v = heads(layer.v(states))
    if cache is not None:
        k, v = cache.update(k, v, layer.layer_idx)
    return q, k, v


def gated_cross_residual(layer, hidden, attended, row_mask):
    x = hidden + layer.cross_attn_attn_gate.tanh() * attended
    y = layer.mlp(layer.post_attention_layernorm(x))
    if row_mask is not None:
        y = y * row_mask.squeeze(1)
    return x + layer.cross_attn_mlp_gate.tanh() * y


def image_visibility(mask, patches, length, dtype):
    return image_attention_bias(mask[:, -length:].flatten(2), patches, dtype, unmask_empty_queries=True)
