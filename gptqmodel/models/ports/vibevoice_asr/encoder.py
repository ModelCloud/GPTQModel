# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Two causal waveform encoders and the dense audio projector."""

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.llama_layers import LlamaRMSNorm, TwoProjectionMLP


_CPU_AUDIO_CHUNK_LIMIT = 2 ** 15 - 1


class AudioCausalConv(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, *, stride=1, groups=1):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, groups=groups)
        self.history_width = kernel_size - stride

    def forward(self, audio, history):
        width = self.history_width
        if width:
            previous = history.get(self)
            audio = F.pad(audio, (width, 0)) if previous is None else torch.cat((previous, audio), dim=-1)
            history[self] = audio[..., -width:].clone()
        return super().forward(audio)


class AudioFeedForward(TwoProjectionMLP):
    def __init__(self, config, width):
        super().__init__(width, config.ffn_expansion * width, bias=True, linear=nn.Linear)
        self.act_fn = ACT2FN[config.hidden_act]


class AudioResidualBlock(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(width, config.rms_norm_eps)
        self.mixer = AudioCausalConv(width, width, config.kernel_size, groups=width)
        self.layer_scale_init = config.layer_scale_init_value
        self.mixer_scale = nn.Parameter(torch.full((width,), config.layer_scale_init_value))
        self.pre_feedforward_layernorm = LlamaRMSNorm(width, config.rms_norm_eps)
        self.mlp = AudioFeedForward(config, width)
        self.mlp_scale = nn.Parameter(torch.full((width,), config.layer_scale_init_value))

    def forward(self, audio, history):
        normalized = self.input_layernorm(audio.transpose(1, 2)).transpose(1, 2)
        audio = audio + self.mixer(normalized, history) * self.mixer_scale[:, None]
        residual = self.mlp(self.pre_feedforward_layernorm(audio.transpose(1, 2))).transpose(1, 2)
        return audio + residual * self.mlp_scale[:, None]


class AudioEncoderStage(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        width = config.filters * (2 ** index)
        if index == 0:
            self.conv = AudioCausalConv(config.channels, width, config.kernel_size)
        else:
            stride = config.downsampling_ratios[index - 1]
            self.conv = AudioCausalConv(width // 2, width, 2 * stride, stride=stride)
        self.layers = nn.ModuleList(AudioResidualBlock(config, width) for _ in range(config.depths[index]))

    def forward(self, audio, history):
        audio = self.conv(audio, history)
        for block in self.layers:
            audio = block(audio, history)
        return audio


class VibeVoiceAudioEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stages = nn.ModuleList(AudioEncoderStage(config, index) for index in range(len(config.depths)))
        width = config.filters * (2 ** (len(config.depths) - 1))
        self.projection = AudioCausalConv(width, config.hidden_size, config.kernel_size)

    def forward(self, audio, history):
        for stage in self.stages:
            audio = stage(audio, history)
        return self.projection(audio, history).transpose(1, 2)


class AudioProjector(nn.Module):
    def __init__(self, input_width, text_width):
        super().__init__()
        self.up = nn.Linear(input_width, text_width)
        self.norm = LlamaRMSNorm(text_width)
        self.down = nn.Linear(text_width, text_width)

    def forward(self, latent):
        return self.down(self.norm(self.up(latent)))


class VibeVoiceAudioTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        acoustic = config.acoustic_tokenizer_encoder_config
        semantic = config.semantic_tokenizer_encoder_config
        self.hop_length = acoustic.hop_length
        self.chunk_size = config.acoustic_tokenizer_chunk_size
        self.vae_std = acoustic.vae_std
        self.acoustic_encoder = VibeVoiceAudioEncoder(acoustic)
        self.semantic_encoder = VibeVoiceAudioEncoder(semantic)
        self.acoustic_projector = AudioProjector(acoustic.hidden_size, config.text_config.hidden_size)
        self.semantic_projector = AudioProjector(semantic.hidden_size, config.text_config.hidden_size)

    @torch.no_grad()
    def _encode(self, audio):
        acoustic_history, semantic_history = {}, {}
        acoustic, semantic = [], []
        chunk_size = self.chunk_size
        if audio.device.type == "cpu":
            # oneDNN's AArch64 depthwise convolution rejects longer signal axes.
            # Hop-aligned boundaries retain the same causal windows.
            cpu_chunk = max(1, _CPU_AUDIO_CHUNK_LIMIT // self.hop_length) * self.hop_length
            chunk_size = min(chunk_size, cpu_chunk)
        for chunk in audio.split(chunk_size, dim=-1):
            acoustic.append(self.acoustic_encoder(chunk, acoustic_history))
            semantic.append(self.semantic_encoder(chunk, semantic_history))
        return torch.cat(acoustic, dim=1), torch.cat(semantic, dim=1)

    def forward(self, audio, sample):
        if audio.ndim != 3 or audio.shape[1] != 1 or audio.shape[-1] == 0 or audio.shape[-1] % self.hop_length:
            raise ValueError("VibeVoice ASR expects audio shaped [batch, 1, samples] padded to its hop length")
        audio = audio.to(self.acoustic_encoder.stages[0].conv.weight)
        acoustic, semantic = self._encode(audio)
        if sample:
            scale = self.vae_std * acoustic.new_empty(acoustic.shape[0]).normal_()
            acoustic = acoustic + scale[:, None, None] * torch.randn_like(acoustic)
        return acoustic, self.acoustic_projector(acoustic) + self.semantic_projector(semantic)
