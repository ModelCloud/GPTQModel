# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Encode WavTokenizer waveforms into a single Euclidean codebook."""

import torch
import torch.nn.functional as F
from torch import nn

from .dimensions import StandaloneConfigBoundary
from .model_config import _positive_int


class _FramedConv(nn.Module):
    def __init__(self, config, inputs, outputs, kernel, stride=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, kernel, stride=stride, dilation=dilation)
        self.padding = (kernel - 1) * dilation + 1 - stride
        self.pad_mode = config["pad_mode"]
        self.left = self.padding if config["use_causal_conv"] else (self.padding + 1) // 2
        if config["norm_type"] == "weight_norm":
            nn.utils.parametrizations.weight_norm(self.conv)
            self.norm = nn.Identity()
        else:
            self.norm = nn.GroupNorm(1, outputs)

    def forward(self, x):
        length = x.size(-1)
        right = self.padding - self.left + (-length % self.conv.stride[0])
        # Reflection needs enough samples even when encoding a partial first frame.
        extra = max(0, max(self.left, right) + 1 - length) if self.pad_mode == "reflect" else 0
        if extra:
            x = F.pad(x, (0, extra))
        x = F.pad(x, (self.left, right), mode=self.pad_mode)
        return self.norm(self.conv(x[..., :length + self.left + right]))


class _SeanetResidual(nn.Module):
    def __init__(self, config, width, dilation):
        super().__init__()
        bottleneck = width // config["compress"]
        if not bottleneck:
            raise ValueError("WavTokenizer residual convolution requires a positive bottleneck")
        self.block = nn.Sequential(
            nn.ELU(), _FramedConv(config, width, bottleneck, config["residual_kernel_size"], dilation=dilation),
            nn.ELU(), _FramedConv(config, bottleneck, width, 1),
        )
        self.shortcut = _FramedConv(config, width, width, 1) if config["use_conv_shortcut"] else nn.Identity()

    def forward(self, x):
        return self.shortcut(x) + self.block(x)


class _ResidualLSTM(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.lstm = nn.LSTM(width, width, depth, batch_first=True)

    def forward(self, x):
        frames = x.transpose(1, 2)
        return (self.lstm(frames)[0] + frames).transpose(1, 2)


def wav_encoder_layers(config):
    width = config["filters"]
    layers = [_FramedConv(config, config["audio_channels"], width, config["kernel_size"])]
    for ratio in reversed(config["upsampling_ratios"]):
        layers.extend(
            _SeanetResidual(config, width, config["dilation_growth_rate"]**i) for i in range(config["residual_layers"])
        )
        layers.extend((nn.ELU(), _FramedConv(config, width, width * 2, 2 * ratio, stride=ratio)))
        width *= 2
    layers.extend((
        _ResidualLSTM(width, config["lstm_layers"]), nn.ELU(),
        _FramedConv(config, width, config["hidden_size"], config["last_kernel_size"]),
    ))
    return nn.Sequential(*layers)


def wav_code_indices(x, centers):
    # Retain full distances so near ties round in the published score domain.
    distance = x.square().sum(dim=-1, keepdim=True) - 2 * (x @ centers.T) + centers.square().sum(dim=-1)
    return distance.argmin(dim=-1)


class _WavCodebook(nn.Module):
    def __init__(self, size, width):
        super().__init__()
        for name, shape in (
            ("embed", (size, width)), ("embed_avg", (size, width)), ("cluster_size", (size,)), ("inited", (1,)),
        ):
            self.register_buffer(name, torch.empty(shape))

    def forward(self, x):
        return wav_code_indices(x.transpose(1, 2), self.embed)


class WavTokenizerEncoder(nn.Module, metaclass=StandaloneConfigBoundary):
    def __init__(self, config):
        super().__init__()
        config = {
            "audio_channels": 1, "filters": 32, "upsampling_ratios": (6, 5, 5, 4),
            "residual_layers": 1, "dilation_growth_rate": 2, "compress": 2, "use_conv_shortcut": True,
            "use_causal_conv": False, "pad_mode": "reflect", "norm_type": "weight_norm", "kernel_size": 7,
            "last_kernel_size": 7, "residual_kernel_size": 3, "lstm_layers": 2, "hidden_size": 512,
            "codebook_size": 4096, **config,
        }
        for name in (
            "filters", "dilation_growth_rate", "compress", "kernel_size", "last_kernel_size",
            "residual_kernel_size", "lstm_layers", "hidden_size", "codebook_size",
        ):
            _positive_int(config[name], f"audio_config.{name}")
        ratios = config["upsampling_ratios"]
        residuals = config["residual_layers"]
        if (
            config.get("model_type") not in (None, "wavtokenizer", "wavtokenizer_encoder")
            or config["audio_channels"] != 1 or config.get("codebook_dim", config["hidden_size"]) != config["hidden_size"]
            or config["norm_type"] not in ("weight_norm", "time_group_norm")
            or config["pad_mode"] not in ("reflect", "constant", "replicate", "circular")
            or not isinstance(ratios, (list, tuple)) or not ratios
            or any(type(ratio) is not int or ratio < 1 for ratio in ratios)
            or type(residuals) is not int or residuals < 0
        ):
            raise ValueError("Apertus requires a mono WavTokenizer encoder with a matching codebook width")
        self.codebook_size = config["codebook_size"]
        self.encoder = nn.Module()
        self.encoder.layers = wav_encoder_layers(config)
        self.quantizer = nn.Module()
        self.quantizer.codebook = _WavCodebook(self.codebook_size, config["hidden_size"])

    def forward(self, waveforms):
        return self.quantizer.codebook(self.encoder.layers(waveforms.to(self.encoder.layers[0].conv.bias)))
