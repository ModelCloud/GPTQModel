# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inference for the standard 48 kHz YuE2 variational audio codec."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.utils.safe import safetensors_load_file


class SnakeBeta(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(width))
        self.beta = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        phase = x * self.alpha.exp()[:, None]
        return x + phase.sin().square() / (self.beta.exp()[:, None] + 1e-9)


class Stack(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class Residual(Stack):
    def __init__(self, width, dilation):
        super().__init__(
            SnakeBeta(width), nn.Conv1d(width, width, 7, padding=3 * dilation, dilation=dilation),
            SnakeBeta(width), nn.Conv1d(width, width, 1),
        )

    def forward(self, x):
        return x + super().forward(x)


def _stage(start, end, stride, upsample):
    width = end if upsample else start
    residuals = [Residual(width, dilation) for dilation in (1, 3, 9)]
    conv = nn.ConvTranspose1d if upsample else nn.Conv1d
    transition = [SnakeBeta(start), conv(start, end, 2 * stride, stride=stride, padding=(stride + 1) // 2)]
    return Stack(*(transition + residuals if upsample else residuals + transition))


class YuE2VAE(nn.Module):
    def __init__(self, channels=64, c_mults=(1, 2, 4, 8, 16, 32), strides=(2, 2, 4, 4, 5, 6),
                 latent_dim=64, audio_channels=2, sample_rate=48000):
        super().__init__()
        self.sample_rate = sample_rate
        self.downsampling_ratio = math.prod(strides)
        widths = [channels] + [channels * factor for factor in c_mults]
        stages = list(zip(widths[:-1], widths[1:], strides, strict=True))
        self.encoder = Stack(
            nn.Conv1d(audio_channels, channels, 7, padding=3),
            *(_stage(a, b, stride, False) for a, b, stride in stages),
            SnakeBeta(widths[-1]), nn.Conv1d(widths[-1], latent_dim * 2, 3, padding=1),
        )
        self.decoder = Stack(
            nn.Conv1d(latent_dim, widths[-1], 7, padding=3),
            *(_stage(b, a, stride, True) for a, b, stride in reversed(stages)),
            SnakeBeta(channels), nn.Conv1d(channels, audio_channels, 7, padding=3, bias=False),
        )

    @classmethod
    def load(cls, model_id_or_path):
        """Load the original local release, folding weight normalization once."""
        path = Path(model_id_or_path)
        config = json.loads((path / "config.json").read_text())
        if config["model_type"] != "yue2_vae" or config.get("release_variant", "standard") != "standard":
            raise ValueError("Expected the standard YuE2 VAE checkpoint")
        enc = config["encoder_config"]
        with torch.device("meta"):
            model = cls(enc["channels"], enc["c_mults"], enc["strides"], config["latent_dim"],
                        config["audio_channels"], config["sample_rate"])
        state = safetensors_load_file(str(path / "model.safetensors"))
        for name in list(state):
            if name.endswith(".weight_v"):
                prefix = name.removesuffix("_v")
                v = state.pop(name)
                g = state.pop(prefix + "_g")
                state[prefix] = v * (g / torch.linalg.vector_norm(v, dim=(1, 2), keepdim=True))
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()

    def encode(self, audio, sample=False):
        """Convert [batch, channels, samples] into [batch, frames, latent_dim]."""
        mean, scale = self.encoder(audio).transpose(1, 2).chunk(2, dim=-1)
        if sample:
            return mean + (F.softplus(scale) + 1e-4) * torch.randn_like(mean)
        return mean

    def decode(self, latents):
        return self.decoder(latents.transpose(1, 2))

    def forward(self, audio):
        return self.decode(self.encode(audio))
