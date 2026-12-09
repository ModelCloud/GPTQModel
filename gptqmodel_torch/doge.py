# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed dense Doge with value-dependent attention and learned residual gains."""

import torch
from torch import nn

from .attention import doge_attention_bias
from .dense_decoder_config import doge_config
from .llama import _Attention, _Layer, _StandaloneDecoder


class _DogeAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.keep = config["keep_window_size"]
        self.A = nn.Parameter(torch.zeros(kv_heads))
        self.dt_proj = nn.Linear(kv_heads * head_dim, kv_heads, bias=config["attention_bias"])

    def attend(self, q, k, v, mask):
        bias = doge_attention_bias(v, mask, q.size(-2), self.repeats, self.A, self.dt_proj, self.keep)
        return super().attend(q, k, v, bias)


class _DogeLayer(_Layer):
    attention_class = _DogeAttention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.input_residual = nn.Parameter(torch.ones(config["hidden_size"]))
        self.post_attention_residual = nn.Parameter(torch.ones(config["hidden_size"]))

    def forward(self, x, rotations, mask, cache):
        x = x * self.input_residual + self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        return x * self.post_attention_residual + self.mlp(self.post_attention_layernorm(x))


class StandaloneDoge(_StandaloneDecoder):
    family = "doge"
    layer_class = _DogeLayer

    def __init__(self, config):
        super().__init__(doge_config(config))
