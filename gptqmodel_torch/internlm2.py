# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed dense InternLM2 and InternLM2.5 decoder."""

import torch
from torch import nn

from .llama import _MLP, _Attention, _positive_int, _RMSNorm, _StandaloneDecoder, packed_linear
from .nn import rotary_cos_sin


class _InternAttention(_Attention):
    output_projection_name = "wo"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.index = index
        self.head_dim = head_dim
        self.kv_heads = kv_heads
        self.repeats = heads // kv_heads
        self.per_head_qk_norm = False
        self.scale = None
        width = config["hidden_size"]
        self.wqkv = packed_linear(config, width, (heads + 2 * kv_heads) * head_dim, group, config["bias"])
        self.wo = packed_linear(config, width, width, group, config["bias"])

    def project_qkv(self, x):
        # Each KV group stores all its query heads followed by its own key and value.
        fused = self.wqkv(x).reshape(*x.shape[:2], self.kv_heads, self.repeats + 2, self.head_dim)
        query, key, value = fused.split((self.repeats, 1, 1), dim=-2)
        return query.flatten(2), key.flatten(2), value.flatten(2)


class _FeedForward(_MLP):
    gate_name = "w1"
    up_name = "w3"
    down_name = "w2"


class _InternLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.attention = _InternAttention(config, index, heads, kv_heads, head_dim, group)
        self.feed_forward = _FeedForward(config, group)
        width, eps = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        self.attention_norm = _RMSNorm(width, eps)
        self.ffn_norm = _RMSNorm(width, eps)

    def forward(self, x, rotations, mask, cache):
        x = x + self.attention(self.attention_norm(x), rotations, mask, cache)
        return x + self.feed_forward(self.ffn_norm(x))


class StandaloneInternLM2(_StandaloneDecoder):
    family = "internlm2"
    layer_class = _InternLayer
    token_embedding_name = "tok_embeddings"
    lm_projection_name = "output"
    tied_embedding_key = "model.tok_embeddings.weight"
    tied_head_key = "output.weight"

    def __init__(self, config):
        config = dict(config)
        if type(config.setdefault("bias", True)) is not bool:
            raise ValueError("InternLM2 bias must be a boolean")
        if config.get("sliding_window") is not None or config.get("mlp_bias"):
            raise ValueError("InternLM2 requires full attention and bias-free MLP projections")
        super().__init__(config)
        if self.head_dim * config["num_attention_heads"] != config["hidden_size"]:
            raise ValueError("InternLM2 head dimensions must cover hidden_size")
        if self.rope["type"] not in ("linear", "dynamic", "default"):
            raise ValueError("Unsupported InternLM2 rotary scaling")
        self.max_positions = _positive_int(config.get("max_position_embeddings", 2048), "max_position_embeddings")
        if self.rope["type"] == "dynamic" and self.head_dim <= 2:
            raise ValueError("Dynamic NTK requires a head dimension greater than two")

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_embeddings_for_step(position_ids, dtype, None)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        kind = self.rope["type"]
        if kind != "dynamic":
            if kind == "linear":
                position_ids = position_ids.float() / self.rope["factor"]
            return super().rotary_embeddings(position_ids, dtype)
        if getattr(cache, "is_paged_dispatch_cache", False):
            length = position_ids.amax(dim=-1, keepdim=True).unsqueeze(-1) + 1
        else:
            length = position_ids.max() + 1
        factor = self.rope["factor"]
        stretch = factor * length.float().clamp_min(self.max_positions) / self.max_positions - (factor - 1)
        base = self.rope["theta"] * stretch.pow(self.head_dim / (self.head_dim - 2))
        exponent = torch.arange(0, self.head_dim, 2, device=position_ids.device).float() / self.head_dim
        inv_freq = base.pow(exponent).reciprocal()
        cos, sin = rotary_cos_sin(position_ids, inv_freq, dtype)
        return cos.unsqueeze(1), sin.unsqueeze(1)
