# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Encodec 32 kHz waveform codec used by MusicGen composite releases."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class WeightNormalizedConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, *, stride, dilation, transpose):
        super().__init__()
        shape = (in_channels, out_channels, kernel) if transpose else (out_channels, in_channels, kernel)
        self.weight_g = nn.Parameter(torch.ones(shape[0], 1, 1))
        self.weight_v = nn.Parameter(torch.empty(shape))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.kaiming_uniform_(self.weight_v, a=math.sqrt(5))
        self.stride = stride
        self.dilation = dilation
        self.transpose = transpose

    def forward(self, x):
        weight = torch._weight_norm(self.weight_v, self.weight_g, 0)
        if self.transpose:
            return F.conv_transpose1d(x, weight, self.bias, stride=self.stride)
        return F.conv1d(x, weight, self.bias, stride=self.stride, dilation=self.dilation)


class CodecConv(nn.Module):
    def __init__(self, cfg, in_channels, out_channels, kernel, stride=1, dilation=1, transpose=False):
        super().__init__()
        self.conv = WeightNormalizedConv(in_channels, out_channels, kernel, stride=stride, dilation=dilation,
                                         transpose=transpose)
        self.stride = stride
        self.padding = (kernel - 1) * dilation + 1 - stride
        self.transpose = transpose
        self.causal = cfg["use_causal_conv"]
        self.pad_mode = cfg["pad_mode"]
        self.trim_right_ratio = cfg["trim_right_ratio"]

    def forward(self, x):
        if self.transpose:
            y = self.conv(x)
            right = math.ceil(self.padding * self.trim_right_ratio) if self.causal else self.padding // 2
            left = self.padding - right
            return y[..., left:y.shape[-1] - right]
        extra = (-x.shape[-1]) % self.stride
        right = 0 if self.causal else self.padding // 2
        left = self.padding - right
        right += extra
        # Reflect padding needs at least one original sample beyond its reach.
        if self.pad_mode == "reflect" and max(left, right) >= x.shape[-1]:
            extension = max(left, right) - x.shape[-1] + 1
            x = F.pad(x, (0, extension))
            x = F.pad(x, (left, right), mode="reflect")[..., :-extension]
        elif left or right:
            x = F.pad(x, (left, right), mode=self.pad_mode)
        return self.conv(x)


class CodecResidual(nn.Module):
    def __init__(self, cfg, width, dilation):
        super().__init__()
        hidden = width // cfg["compress"]
        self.block = nn.Sequential(nn.ELU(), CodecConv(cfg, width, hidden, cfg["residual_kernel_size"], dilation=dilation),
                                   nn.ELU(), CodecConv(cfg, hidden, width, 1))
        self.shortcut = CodecConv(cfg, width, width, 1) if cfg["use_conv_shortcut"] else nn.Identity()

    def forward(self, x):
        return self.shortcut(x) + self.block(x)


class CodecRecurrent(nn.Module):
    def __init__(self, size, layers):
        super().__init__()
        self.lstm = nn.LSTM(size, size, layers, batch_first=True)

    def forward(self, x):
        y, _ = self.lstm(x.transpose(1, 2).contiguous())
        return x + y.transpose(1, 2)


class CodecStack(nn.Module):
    def __init__(self, cfg, decoder):
        super().__init__()
        ratios = cfg["upsampling_ratios"]
        width = cfg["num_filters"] * (2 ** len(ratios) if decoder else 1)
        channels = cfg["audio_channels"]
        latent = cfg["hidden_size"]
        layers = [CodecConv(cfg, latent if decoder else channels, width, cfg["kernel_size"])]
        if decoder:
            layers.append(CodecRecurrent(width, cfg["num_lstm_layers"]))
        for ratio in ratios if decoder else reversed(ratios):
            if decoder:
                layers.extend([nn.ELU(), CodecConv(cfg, width, width // 2, 2 * ratio, ratio, transpose=True)])
                width //= 2
            for i in range(cfg["num_residual_layers"]):
                layers.append(CodecResidual(cfg, width, cfg["dilation_growth_rate"] ** i))
            if not decoder:
                layers.extend([nn.ELU(), CodecConv(cfg, width, 2 * width, 2 * ratio, ratio)])
                width *= 2
        if not decoder:
            layers.append(CodecRecurrent(width, cfg["num_lstm_layers"]))
        layers.extend([nn.ELU(), CodecConv(cfg, width, channels if decoder else latent, cfg["last_kernel_size"])])
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class CodecCodebook(nn.Module):
    def __init__(self, size, width):
        super().__init__()
        self.register_buffer("embed", torch.zeros(size, width))
        self.register_buffer("embed_avg", torch.zeros(size, width))
        self.register_buffer("cluster_size", torch.zeros(size))
        self.register_buffer("inited", torch.ones(1))

    def indices(self, x):
        source = x.float()
        codes = self.embed.float()
        scores = 2 * (source @ codes.T) - codes.square().sum(-1)
        return scores.argmax(-1)


class CodecQuantizerStage(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.codebook = CodecCodebook(settings["codebook_size"], settings["codebook_dim"])


class CodecVQ(nn.Module):
    def __init__(self, cfg, count):
        super().__init__()
        self.layers = nn.ModuleList(CodecQuantizerStage(cfg) for _ in range(count))

    def decode(self, codes):
        return sum(F.embedding(codes[:, i], layer.codebook.embed)
                   for i, layer in enumerate(self.layers[:codes.shape[1]])).transpose(1, 2)

    def encode(self, states, count):
        residual = states.transpose(1, 2)
        indices = []
        for layer in self.layers[:count]:
            ids = layer.codebook.indices(residual)
            indices.append(ids)
            residual = residual - F.embedding(ids, layer.codebook.embed)
        return torch.stack(indices, dim=1)


class MusicgenCodec(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg["norm_type"] != "weight_norm" or cfg["normalize"] or cfg["chunk_length_s"] is not None:
            raise ValueError("Expected the unnormalized, unchunked MusicGen Encodec configuration")
        self.channels = cfg["audio_channels"]
        self.sampling_rate = cfg["sampling_rate"]
        self.encoder = CodecStack(cfg, decoder=False)
        self.decoder = CodecStack(cfg, decoder=True)
        frame_rate = math.ceil(self.sampling_rate / math.prod(cfg["upsampling_ratios"]))
        bits = math.log2(cfg["codebook_size"])
        count = int(1000 * max(cfg["target_bandwidths"]) / (frame_rate * bits))
        self.quantizer = CodecVQ(cfg, count)

    def encode(self, wave, count):
        if wave.ndim != 3 or wave.shape[1] != self.channels or not wave.shape[-1]:
            raise ValueError("Expected a nonempty codec waveform with shape [batch, channels, samples]")
        if not 0 < count <= len(self.quantizer.layers):
            raise ValueError("Invalid number of audio codebooks")
        return self.quantizer.encode(self.encoder(wave), count)

    def decode(self, codes):
        if codes.ndim != 3 or not 0 < codes.shape[1] <= len(self.quantizer.layers) or not codes.shape[-1]:
            raise ValueError("Expected nonempty audio codes with shape [batch, codebooks, frames]")
        return self.decoder(self.quantizer.decode(codes))
