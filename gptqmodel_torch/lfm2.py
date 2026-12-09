# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed LFM2 text decoding with per-request causal convolution and KV state."""

from torch import nn

from .hybrid_decoder import HybridDecoder
from .lfm_config import lfm2_config
from .llama import _W1W3W2MLP, _Attention, _RMSNorm, packed_linear
from .mamba import causal_depthwise


class _Lfm2Attention(_Attention):
    output_projection_name = "out_proj"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.q_layernorm = _RMSNorm(head_dim, config["rms_norm_eps"])
        self.k_layernorm = _RMSNorm(head_dim, config["rms_norm_eps"])

    def position_qk(self, q, k, rotations):
        return super().position_qk(self.q_layernorm(q), self.k_layernorm(k), rotations)


class _ShortConv(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        width = config["hidden_size"]
        kernel = config["conv_L_cache"]
        bias = config["conv_bias"]
        self.in_proj = packed_linear(config, width, width * 3, group, bias)
        self.conv = nn.Conv1d(width, width, kernel, groups=width, padding=kernel - 1, bias=bias)
        self.out_proj = packed_linear(config, width, width, group, bias)

    def forward(self, hidden, mask, cache):
        if mask is not None:
            hidden = hidden * mask
        left, gate, right = self.in_proj(hidden).chunk(3, dim=-1)
        signal = left * right
        if mask is not None:
            signal = signal * mask
        filtered = causal_depthwise(self.conv, signal.transpose(1, 2), cache, self.index)
        return self.out_proj(gate * filtered.transpose(1, 2))


class _Lfm2Block(nn.Module):
    attention_class = _Lfm2Attention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        width = config["hidden_size"]
        eps = config["rms_norm_eps"]
        self.is_conv = config["layer_types"][index] == "conv"
        if self.is_conv:
            self.conv = _ShortConv(config, index, group)
        else:
            self.self_attn = self.attention_class(config, index, heads, kv_heads, head_dim, group)
        self.operator_norm = _RMSNorm(width, eps)
        self.ffn_norm = _RMSNorm(width, eps)
        self.feed_forward = self.make_feed_forward(config, index, group)
        self.sandwich_norm = config["use_sandwich_norm"]
        if self.sandwich_norm:
            self.post_operator_norm = _RMSNorm(width, eps)
            self.post_ffn_norm = _RMSNorm(width, eps)

    def make_feed_forward(self, config, index, group):
        return _W1W3W2MLP(config, group)

    def forward(self, hidden, rotations, mask, recurrent_mask, cache):
        normalized = self.operator_norm(hidden)
        residual = (
            self.conv(normalized, recurrent_mask, cache)
            if self.is_conv
            else self.self_attn(normalized, rotations, mask, cache)
        )
        if self.sandwich_norm:
            residual = self.post_operator_norm(residual)
        hidden = hidden + residual
        output = self.feed_forward(self.ffn_norm(hidden))
        if self.sandwich_norm:
            output = self.post_ffn_norm(output)
        return hidden + output


class _LfmDecoder(HybridDecoder):
    final_norm_name = "embedding_norm"
    mask_single_recurrent_token = True


class StandaloneLfm2(_LfmDecoder):
    family = "lfm2"
    layer_class = _Lfm2Block

    def __init__(self, config):
        super().__init__(lfm2_config(config))
