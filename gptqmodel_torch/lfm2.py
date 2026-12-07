# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed LFM2 text decoding with per-request causal convolution and KV state."""

from functools import partial
from types import SimpleNamespace

from torch import nn

from .hybrid_decoder import HybridDecoder
from .llama import _Attention, _positive_float, _positive_int, _RMSNorm, packed_linear
from .mamba import causal_depthwise
from .minicpm_layers import MiniCPMMLP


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
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        width = config["hidden_size"]
        eps = config["rms_norm_eps"]
        if config["layer_types"][index] == "conv":
            self.conv = _ShortConv(config, index, group)
        else:
            self.self_attn = _Lfm2Attention(config, index, heads, kv_heads, head_dim, group)
        self.operator_norm = _RMSNorm(width, eps)
        self.ffn_norm = _RMSNorm(width, eps)
        self.feed_forward = MiniCPMMLP(
            SimpleNamespace(
                hidden_size=width, intermediate_size=config["intermediate_size"], hidden_act="silu", pretraining_tp=1
            ),
            expert=True,
            linear=partial(packed_linear, config, group_size=group),
        )

    def forward(self, hidden, rotations, mask, recurrent_mask, cache):
        normalized = self.operator_norm(hidden)
        residual = (
            self.conv(normalized, recurrent_mask, cache)
            if hasattr(self, "conv")
            else self.self_attn(normalized, rotations, mask, cache)
        )
        hidden = hidden + residual
        return hidden + self.feed_forward(self.ffn_norm(hidden))


class StandaloneLfm2(HybridDecoder):
    family = "lfm2"
    layer_class = _Lfm2Block
    final_norm_name = "embedding_norm"
    mask_single_recurrent_token = True

    def __init__(self, config):
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        schedule = config.get("layer_types")
        if schedule is None:
            indices = config.get("full_attn_idxs")
            indices = list(range(count)) if indices is None else indices
            if not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < count for i in indices):
                raise ValueError("Invalid LFM2 attention indices")
            schedule = ["full_attention" if index in indices else "conv" for index in range(count)]
        if (
            not isinstance(schedule, list)
            or len(schedule) != count
            or any(kind not in ("conv", "full_attention") for kind in schedule)
            or config.get("sliding_window") is not None
            or config.get("use_attention_gate")
            or config.get("use_sandwich_norm")
        ):
            raise ValueError("Invalid or unsupported LFM2 layer configuration")
        width = _positive_int(config.get("block_ff_dim", config.get("intermediate_size")), "intermediate_size")
        adjust = config.get("block_auto_adjust_ff_dim", True)
        bias = config.get("conv_bias", False)
        if type(adjust) is not bool or type(bias) is not bool:
            raise ValueError("LFM2 convolution bias and feed-forward adjustment must be booleans")
        if adjust:
            multiple = _positive_int(config.get("block_multiple_of", 256), "block_multiple_of")
            factor = _positive_float(config.get("block_ffn_dim_multiplier", 1.0), "block_ffn_dim_multiplier")
            width = (int((2 * width // 3) * factor) + multiple - 1) // multiple * multiple
        super().__init__({
            "rope_theta": 1e6,
            "num_key_value_heads": 8,
            **config,
            "tie_word_embeddings": config.get("tie_embedding", config.get("tie_word_embeddings", True)),
            "rms_norm_eps": config.get("norm_eps", 1e-5),
            "layer_types": schedule,
            "intermediate_size": width,
            "conv_L_cache": _positive_int(config.get("conv_L_cache", 3), "conv_L_cache"),
            "conv_bias": bias,
        })
