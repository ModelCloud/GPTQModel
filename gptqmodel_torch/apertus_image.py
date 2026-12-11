# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Apertus 1.5 image tokenizer and bounded dot-product code assignment."""

import torch
import torch.nn.functional as F
from torch import nn

from .dimensions import StandaloneConfigBoundary
from .model_config import _positive_int


def _group_norm(width):
    return nn.GroupNorm(32, width, eps=1e-6)


class _SpatialResidual(nn.Module):
    def __init__(self, inputs, outputs, dropout):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = _group_norm(inputs), _group_norm(outputs)
        self.conv1, self.conv2 = nn.Conv2d(inputs, outputs, 3, padding=1), nn.Conv2d(outputs, outputs, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.nin_shortcut = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)

    def forward(self, x):
        hidden = self.conv1(F.silu(self.input_layernorm(x)))
        return self.nin_shortcut(x) + self.conv2(self.dropout(F.silu(self.post_attention_layernorm(hidden))))


class _SpatialAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = _group_norm(width)
        self.q, self.k, self.v, self.proj_out = (nn.Conv2d(width, width, 1) for _ in range(4))

    def forward(self, x):
        h = self.norm(x)
        q, k, v = (proj(h).flatten(2).transpose(1, 2).unsqueeze(1) for proj in (self.q, self.k, self.v))
        attended = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj_out(attended.squeeze(1).transpose(1, 2).reshape_as(x))


class _SpatialDownsample(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, stride=2)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class _SpatialStage(nn.Module):
    def __init__(self, inputs, width, count, attention, downsample, dropout):
        super().__init__()
        self.layers = nn.Sequential()
        for i in range(count):
            block = nn.Sequential()
            block.add_module("resnet", _SpatialResidual(inputs if i == 0 else width, width, dropout))
            if attention:
                block.add_module("self_attn", _SpatialAttention(width))
            self.layers.append(block)
        self.downsample = _SpatialDownsample(width) if downsample else nn.Identity()

    def forward(self, x):
        return self.downsample(self.layers(x))


class _ImageEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        base, latent = config["base_channels"], config["latent_channels"]
        multipliers, attention = config["channel_multiplier"], config["attn_resolutions"]
        self.conv_in = nn.Conv2d(config["in_channels"], base, 3, padding=1)
        widths = [base, *(base * n for n in multipliers)]
        self.stages = nn.Sequential(*(
            _SpatialStage(
                inputs, width, config["res_blocks"], config["resolution"] // 2**i in attention,
                i < len(multipliers) - 1, config["dropout"],
            )
            for i, (inputs, width) in enumerate(zip(widths[:-1], widths[1:], strict=True))
        ))
        width = widths[-1]
        self.mid = nn.Sequential()
        self.mid.add_module("block_1", _SpatialResidual(width, width, config["dropout"]))
        self.mid.add_module("self_attn", _SpatialAttention(width))
        self.mid.add_module("block_2", _SpatialResidual(width, width, config["dropout"]))
        self.norm_out = _group_norm(width)
        self.conv_out = nn.Conv2d(width, latent, 3, padding=1)

    def forward(self, pixels):
        # Integrated offload hooks place the input after onloading this convolution.
        pixels = pixels.to(dtype=self.conv_in.weight.dtype)
        hidden = self.mid(self.stages(self.conv_in(pixels)))
        return self.conv_out(F.silu(self.norm_out(hidden)))


class _ImageQuantizer(nn.Module):
    def __init__(self, width, size):
        super().__init__()
        self.embedding = nn.Linear(width, size, bias=False)

    def forward(self, vectors):
        batch, _, height, width = vectors.shape
        vectors = vectors.flatten(2).transpose(1, 2)
        scores = (self.embedding(tile).argmax(dim=-1) for tile in vectors.split(128, dim=1))
        return torch.cat(tuple(scores), dim=1).reshape(batch, height, width)


class ApertusImageTokenizer(nn.Module, metaclass=StandaloneConfigBoundary):
    def __init__(self, config):
        super().__init__()
        config = {
            "in_channels": 3, "base_channels": 256, "latent_channels": 256, "embed_dim": 256,
            "codebook_size": 131072, "resolution": 256, "channel_multiplier": (1, 1, 2, 2, 4),
            "attn_resolutions": (16,), "res_blocks": 4, "dropout": 0.0, **config,
        }
        for name in (
            "in_channels", "base_channels", "latent_channels", "embed_dim", "codebook_size", "resolution",
            "res_blocks",
        ):
            _positive_int(config[name], f"vision_config.{name}")
        multipliers = config["channel_multiplier"]
        attention = config["attn_resolutions"]
        if (
            config.get("model_type") not in (None, "apertus1p5_vision_tokenizer")
            or config["base_channels"] % 32 or not isinstance(multipliers, (tuple, list)) or not multipliers
            or any(type(n) is not int or n < 1 for n in multipliers)
            or not isinstance(attention, (tuple, list))
            or any(type(n) is not int or n < 1 for n in attention)
        ):
            raise ValueError("Expected Apertus image tokenizer channel groups and resolution schedule")
        self.factor = 2 ** (len(multipliers) - 1)
        self.codebook_size = config["codebook_size"]
        self.encoder = _ImageEncoder(config)
        self.quant_conv = nn.Conv2d(config["latent_channels"], config["embed_dim"], 1)
        self.quantize = _ImageQuantizer(config["embed_dim"], self.codebook_size)

    def forward(self, pixels):
        pixels = pixels.to(device=self.encoder.conv_in.weight.device)
        return image_codes(pixels, self.encoder, self.quant_conv, self.quantize)


def image_codes(pixels, encoder, quant_conv, quantize):
    return quantize(quant_conv(encoder(pixels)))
