# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Waveform patch encoder and bidirectional audio context for ZONOS3-Small."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..zac.encoding import AnalysisStage
from ..zac.modeling import resample


class WaveEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        cfg = dict(config, attention_bias=False, layer_scale_initial_scale=0.01, norm_eps=1e-5,
                   rope_parameters={"rope_theta": 10000.0})
        width = 1
        stages = []
        for i in range(len(cfg["depths"])):
            stage = AnalysisStage(cfg, i, width)
            stages.append(stage)
            width = stage.output_proj.out_features
        self.stages = nn.Sequential(*stages)
        self.rate = cfg["sampling_rate"]
        self.hop = self.rate // cfg["frame_rate"]
        self.internal_rate = math.prod(cfg["patch_sizes"]) * cfg["frame_rate"]

    def forward(self, wave):
        if wave.ndim != 2 or wave.size(0) != 1 or not wave.size(1) or not wave.is_floating_point():
            raise ValueError("Expected one mono waveform with shape [1, samples]")
        wave = F.pad(wave, (0, -wave.size(1) % self.hop))
        values = resample(wave, self.rate, self.internal_rate)
        return self.stages(values.unsqueeze(-1).to(self.stages[0].input_proj.weight))


class ContextLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        self.attn_heads = cfg["num_attention_heads"]
        self.head_dim = width // self.attn_heads
        self.eps = cfg["qk_norm_eps"]
        self.input_layernorm = nn.RMSNorm(width, eps=cfg["rms_norm_eps"])
        self.ffn_norm = nn.RMSNorm(width, eps=cfg["rms_norm_eps"])
        self.temperature = nn.Parameter(torch.ones(1, self.attn_heads, 1))
        self.fused_qkv = nn.Linear(width, width * 3, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.fused_gate_up = nn.Linear(width, 2 * cfg["intermediate_size"], bias=False)
        self.down = nn.Linear(cfg["intermediate_size"], width, bias=False)

    def forward(self, x):
        q, k, v = self.fused_qkv(self.input_layernorm(x)).unflatten(-1, (3, self.attn_heads, self.head_dim)).unbind(2)
        steps = torch.arange(x.size(1), device=x.device)
        freq = 1.0 / 10000 ** (torch.arange(0, self.head_dim, 2, device=x.device).float() / self.head_dim)
        angle = torch.outer(steps.float(), freq).repeat(1, 2)

        def rotate(values):
            h = F.rms_norm(values, (self.head_dim,), eps=self.eps).transpose(1, 2)
            a, b = h.chunk(2, -1)
            return h * angle.cos().to(x) + torch.cat((-b, a), -1) * angle.sin().to(x)

        context = F.scaled_dot_product_attention(rotate(q) * self.temperature[..., None], rotate(k), v.transpose(1, 2))
        x = x + self.out(context.transpose(1, 2).flatten(2))
        gate, up = self.fused_gate_up(self.ffn_norm(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up)


class ContextEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        self.in_norm = nn.RMSNorm(cfg["audio_latent_size"], eps=cfg["rms_norm_eps"])
        self.w_in = nn.Linear(cfg["audio_latent_size"], width, bias=False)
        self.layers = nn.Sequential(*(ContextLayer(cfg) for _ in range(cfg["num_hidden_layers"])))
        self.out_norm = nn.RMSNorm(width, eps=cfg["rms_norm_eps"])

    def forward(self, x):
        return self.out_norm(self.layers(self.w_in(self.in_norm(x))))


class AudioContext(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.wave_encoder = WaveEncoder(cfg.wave_encoder_config)
        self.tower = ContextEncoder(cfg.audio_config)
        self.group = cfg.audio_latents_per_token
        self.proj1 = nn.Linear(self.group * cfg.audio_config["hidden_size"], cfg.hidden_size, bias=False)
        self.proj2 = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.latents_proj = nn.Linear(self.group * cfg.audio_config["audio_latent_size"], cfg.hidden_size)

    def forward(self, wave, stride):
        if not 1 <= stride <= self.group:
            raise ValueError("Invalid number of audio frames per context token")
        latents = self.wave_encoder(wave)

        def pack(x):
            values = F.pad(x, (0, 0, 0, -x.size(1) % stride)).reshape(-1, stride, x.size(-1))
            return F.pad(values, (0, 0, 0, self.group - stride)).flatten(1)

        encoded = self.tower(latents)
        return self.proj2(F.gelu(self.proj1(pack(encoded)))) + self.latents_proj(pack(latents))
