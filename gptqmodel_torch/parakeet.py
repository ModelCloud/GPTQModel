# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch Parakeet Conformer encoder for prepared log-mel frames."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .attention import _AttentionProjections, normalize_empty_attention_queries, split_heads
from .dimensions import model_dimensions
from .llama import _positive_int
from .llava import _Projector


class _Subsampling(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mel_bins = _positive_int(config.get("mel_bins", 80), "Parakeet mel_bins")
        self.factor = _positive_int(config.get("subsampling_factor", 8), "Parakeet subsampling_factor")
        kernel = _positive_int(config.get("subsampling_conv_kernel_size", 3), "Parakeet subsampling kernel")
        channels = _positive_int(config.get("subsampling_conv_channels", 256), "Parakeet subsampling channels")
        if (self.factor < 2 or self.factor & (self.factor - 1)
                or config.get("subsampling_conv_stride", 2) != 2 or not kernel % 2):
            raise ValueError("Parakeet requires power-of-two subsampling with odd stride-two kernels")
        padding = kernel // 2
        self.layers = nn.ModuleList((nn.Conv2d(1, channels, kernel, stride=2, padding=padding), nn.ReLU()))
        for _ in range(self.factor.bit_length() - 2):
            self.layers.extend((
                nn.Conv2d(channels, channels, kernel, stride=2, padding=padding, groups=channels),
                nn.Conv2d(channels, channels, 1),
                nn.ReLU(),
            ))
        bins = (self.mel_bins + self.factor - 1) // self.factor
        self.linear = nn.Linear(bins * channels, config["hidden_size"])

    def forward(self, features, lengths):
        state = features.unsqueeze(1)
        for layer in self.layers:
            state = layer(state)
            if lengths is not None and isinstance(layer, nn.Conv2d):
                lengths = (lengths + layer.stride[0] - 1) // layer.stride[0]
                valid = torch.arange(state.size(2), device=state.device) < lengths[:, None]
                state = state.masked_fill(~valid[:, None, :, None], 0)
        return self.linear(state.transpose(1, 2).flatten(2)), lengths


def _relative_positions(hidden):
    length, width = hidden.shape[1:]
    channels = torch.arange(0, width, 2, device=hidden.device, dtype=torch.float32)
    offsets = torch.arange(length - 1, -length, -1, device=hidden.device)
    angles = offsets[:, None] * 10000.0 ** (-channels / width)
    positions = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
    return positions.to(hidden.dtype).unsqueeze(0)


class _FeedForward(_Projector):
    input_projection = "linear1"
    output_projection = "linear2"

    def __init__(self, config):
        width = config["hidden_size"]
        super().__init__(
            width, config["intermediate_size"], config["attention_bias"], config["hidden_act"], out_features=width,
        )


class _RelativeAttention(_AttentionProjections):
    output_projection_name = "o_proj"

    def __init__(self, config):
        bias = config["attention_bias"]
        super().__init__(config, qkv_bias=bias, out_bias=bias)
        width = config["hidden_size"]
        self.head_dim = width // self.heads
        self.bias_u = nn.Parameter(torch.empty(self.heads, self.head_dim))
        self.bias_v = nn.Parameter(torch.empty(self.heads, self.head_dim))
        self.relative_k_proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden, positions, valid):
        q, k, v = (split_heads(value, self.head_dim).transpose(1, 2) for value in self.project_qkv(hidden))
        relative_keys = split_heads(self.relative_k_proj(positions), self.head_dim).transpose(1, 2)
        relative = (q + self.bias_v[:, None]) @ relative_keys.transpose(-2, -1)
        length = hidden.size(1)
        indices = torch.arange(length, device=hidden.device)
        shift = length - 1 + indices[None, :] - indices[:, None]
        bias = relative.gather(-1, shift.expand(*relative.shape[:-2], -1, -1)) * self.head_dim**-0.5
        q = q + self.bias_u[:, None]
        if valid is not None:
            bias = bias.masked_fill(~valid[:, None, None, :], torch.finfo(bias.dtype).min)
            # A terminal projection can consume a padded query at an exact subsampling boundary.
            q, bias = normalize_empty_attention_queries(q, bias, empty=~valid[:, None, :, None])
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.o_proj(context.transpose(1, 2).reshape_as(hidden))


class _Convolution(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        kernel = config["conv_kernel_size"]
        bias = config["convolution_bias"]
        self.pointwise_conv1 = nn.Conv1d(width, width * 2, 1, bias=bias)
        self.depthwise_conv = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width, bias=bias)
        self.norm = nn.BatchNorm1d(width)
        self.pointwise_conv2 = nn.Conv1d(width, width, 1, bias=bias)
        self.activation = ACT2FN[config["hidden_act"]]

    def forward(self, hidden, valid):
        state = F.glu(self.pointwise_conv1(hidden.transpose(1, 2)), dim=1)
        if valid is not None:
            state = state.masked_fill(~valid[:, None], 0)
        return self.pointwise_conv2(self.activation(self.norm(self.depthwise_conv(state)))).transpose(1, 2)


class _ConformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.feed_forward1 = _FeedForward(config)
        self.self_attn = _RelativeAttention(config)
        self.conv = _Convolution(config)
        self.feed_forward2 = _FeedForward(config)
        self.norm_feed_forward1 = nn.LayerNorm(width)
        self.norm_self_att = nn.LayerNorm(width)
        self.norm_conv = nn.LayerNorm(width)
        self.norm_feed_forward2 = nn.LayerNorm(width)
        self.norm_out = nn.LayerNorm(width)

    def forward(self, hidden, positions, valid):
        hidden = hidden + self.feed_forward1(self.norm_feed_forward1(hidden)) * 0.5
        hidden = hidden + self.self_attn(self.norm_self_att(hidden), positions, valid)
        hidden = hidden + self.conv(self.norm_conv(hidden), valid)
        return self.norm_out(hidden + self.feed_forward2(self.norm_feed_forward2(hidden)) * 0.5)


class ParakeetEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        config = {
            "hidden_size": 1024, "attention_heads": 8, "layers_hidden": 24, "intermediate_size": 4096,
            "attention_bias": False, "convolution_bias": True, "hidden_act": "silu", "conv_kernel_size": 9,
            **model_dimensions(config),
        }
        width = _positive_int(config["hidden_size"], "Parakeet hidden_size")
        heads = _positive_int(config["attention_heads"], "Parakeet attention_heads")
        kernel = _positive_int(config["conv_kernel_size"], "Parakeet convolution kernel")
        _positive_int(config["intermediate_size"], "Parakeet intermediate_size")
        if width % 2 or width % heads or not kernel % 2:
            raise ValueError("Parakeet requires compatible attention dimensions and an odd convolution kernel")
        self.subsampling = _Subsampling(config)
        self.scale = math.sqrt(width) if config.get("scale_input", False) else 1
        self.layers = nn.ModuleList(
            _ConformerBlock(config) for _ in range(_positive_int(config["layers_hidden"], "Parakeet layers_hidden"))
        )

    def forward(self, features, lengths):
        hidden, lengths = self.subsampling(features.to(self.subsampling.linear.weight), lengths)
        hidden = hidden * self.scale
        positions = _relative_positions(hidden)
        valid = None if lengths is None else torch.arange(hidden.size(1), device=hidden.device) < lengths[:, None]
        for layer in self.layers:
            hidden = layer(hidden, positions, valid)
        return hidden
