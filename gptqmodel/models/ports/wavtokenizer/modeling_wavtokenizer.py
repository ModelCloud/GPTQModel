# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Waveform reconstruction from a single WavTokenizer codebook."""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from ..apertus.configuration_wavtokenizer import WavTokenizerConfig
from ..apertus.modeling_wavtokenizer import WavTokenizerEncoderModel, WavTokenizerPreTrainedModel
from ..runtime import ModelOutput, PreTrainedModel, WeightRenaming, can_return_tuple
from ..runtime import initialization as init


@dataclass
class WavTokenizerDecoderOutput(ModelOutput):
    audio_values: torch.Tensor | None = None


@dataclass
class WavTokenizerOutput(ModelOutput):
    audio_values: torch.Tensor | None = None
    audio_codes: torch.Tensor | None = None
    audio_codes_mask: torch.Tensor | None = None


def _group_norm(config):
    return nn.GroupNorm(config.decoder_attention_num_groups, config.decoder_hidden_size, eps=config.norm_eps)


class ResidualConv(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.decoder_hidden_size
        self.input_layernorm = _group_norm(config)
        self.conv1 = nn.Conv1d(width, width, 3, padding=1)
        self.post_attention_layernorm = _group_norm(config)
        self.dropout = nn.Dropout(0.1)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1)

    def forward(self, x):
        branch = self.conv1(F.silu(self.input_layernorm(x)))
        return x + self.conv2(self.dropout(F.silu(self.post_attention_layernorm(branch))))


class TemporalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.decoder_hidden_size
        self.norm = _group_norm(config)
        self.q = nn.Conv1d(width, width, 1)
        self.k = nn.Conv1d(width, width, 1)
        self.v = nn.Conv1d(width, width, 1)
        self.proj_out = nn.Conv1d(width, width, 1)

    def forward(self, x):
        normalized = self.norm(x)
        queries = self.q(normalized).transpose(1, 2)
        scores = torch.bmm(queries, self.k(normalized)) * (queries.size(-1) ** -0.5)
        attended = torch.bmm(self.v(normalized), scores.softmax(dim=-1).transpose(1, 2))
        return x + self.proj_out(attended)


class BandwidthNorm(nn.Module):
    _init_target_attrs = ("scale.weight", "shift.weight")

    def __init__(self, config):
        super().__init__()
        self.scale = nn.Embedding(config.adanorm_num_embeddings, config.decoder_hidden_size)
        self.shift = nn.Embedding(config.adanorm_num_embeddings, config.decoder_hidden_size)
        self.eps = config.norm_eps

    def forward(self, x, bandwidth):
        x = F.layer_norm(x, (x.size(-1),), eps=self.eps)
        return x * self.scale(bandwidth) + self.shift(bandwidth)


class ConvNeXtBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.decoder_hidden_size
        self.dwconv = nn.Conv1d(width, width, 7, padding=3, groups=width)
        self.norm = BandwidthNorm(config)
        self.pwconv1 = nn.Linear(width, config.decoder_intermediate_size)
        self.pwconv2 = nn.Linear(config.decoder_intermediate_size, width)
        self.gamma = nn.Parameter(torch.empty(width))

    def forward(self, x, bandwidth):
        hidden = self.norm(self.dwconv(x).transpose(1, 2), bandwidth)
        hidden = self.pwconv2(F.gelu(self.pwconv1(hidden)))
        return x + (self.gamma * hidden).transpose(1, 2)


class VocosBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = nn.Conv1d(config.codebook_dim, config.decoder_hidden_size, 7, padding=3)
        self.pos_net = nn.Sequential(
            ResidualConv(config), ResidualConv(config), TemporalAttention(config),
            ResidualConv(config), ResidualConv(config), _group_norm(config),
        )
        self.norm = BandwidthNorm(config)
        self.convnext = nn.ModuleList(ConvNeXtBlock(config) for _ in range(config.decoder_num_layers))
        self.final_layernorm = nn.LayerNorm(config.decoder_hidden_size, eps=config.norm_eps)

    def forward(self, vectors, bandwidth):
        features = self.pos_net(self.embed(vectors)).transpose(1, 2)
        features = self.norm(features, bandwidth).transpose(1, 2)
        for layer in self.convnext:
            features = layer(features, bandwidth)
        return self.final_layernorm(features.transpose(1, 2))


class FourierHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_fft = config.n_fft
        self.hop_length = config.hop_length
        self.linear = nn.Linear(config.decoder_hidden_size, self.n_fft + 2)
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)

    def _overlap_add(self, frames, length):
        return F.fold(frames, (1, length), (1, self.n_fft), stride=(1, self.hop_length)).squeeze(2)

    def forward(self, features):
        log_amplitude, phase = self.linear(features).chunk(2, dim=-1)
        spectrum = torch.polar(log_amplitude.exp().clamp_max(100), phase)
        frames = torch.fft.irfft(spectrum, n=self.n_fft).transpose(1, 2)
        window = self.window[:, None]
        length = self.n_fft + (frames.size(-1) - 1) * self.hop_length
        samples = self._overlap_add(frames * window, length)
        envelope = self._overlap_add(window.square().expand(1, -1, frames.size(-1)), length)
        trim = (self.n_fft - self.hop_length) // 2
        return samples[..., trim:length - trim] / envelope[..., trim:length - trim]


class WavTokenizerModel(WavTokenizerPreTrainedModel):
    """Encode mono waveforms and reconstruct them from discrete audio codes."""

    config_class = WavTokenizerConfig

    @staticmethod
    def _load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
        renames = [
            WeightRenaming(rf"backbone\.pos_net\.{index}\.norm1\.", f"backbone.pos_net.{index}.input_layernorm.")
            for index in (0, 1, 3, 4)
        ]
        renames.extend(
            WeightRenaming(rf"backbone\.pos_net\.{index}\.norm2\.", f"backbone.pos_net.{index}.post_attention_layernorm.")
            for index in (0, 1, 3, 4)
        )
        renames.append(WeightRenaming(r"backbone\.final_layer_norm\.", "backbone.final_layernorm."))
        mappings = [*renames, *(load_config.weight_mapping or ())]
        return PreTrainedModel._load_pretrained_model(
            model, state_dict, checkpoint_files, replace(load_config, weight_mapping=mappings), expected_keys,
        )

    def __init__(self, config):
        super().__init__(config)
        self.encoder_model = WavTokenizerEncoderModel(config.encoder_config)
        self.backbone = VocosBackbone(config)
        self.head = FourierHead(config)
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, BandwidthNorm):
            init.ones_(module.scale.weight)
            init.zeros_(module.shift.weight)
        elif isinstance(module, ConvNeXtBlock):
            init.constant_(module.gamma, 1 / self.config.decoder_num_layers)
        elif isinstance(module, FourierHead):
            init.copy_(module.window, torch.hann_window(module.n_fft, device=module.window.device))

    def encode(self, input_values, padding_mask=None, **kwargs):
        return self.encoder_model.encode(input_values, padding_mask=padding_mask, **kwargs)

    @can_return_tuple
    def decode(self, audio_codes, bandwidth_id=0, **kwargs):
        if audio_codes.ndim == 3 and audio_codes.size(1) == 1:
            audio_codes = audio_codes[:, 0]
        if audio_codes.ndim != 2:
            raise ValueError("audio_codes must have shape (batch, frames) or (batch, 1, frames)")
        vectors = self.encoder_model.quantizer.decode(audio_codes)
        bandwidth = torch.as_tensor(bandwidth_id, device=vectors.device, dtype=torch.long)
        return WavTokenizerDecoderOutput(audio_values=self.head(self.backbone(vectors, bandwidth)))

    @can_return_tuple
    def forward(self, input_values, padding_mask=None, **kwargs):
        encoded = self.encode(input_values, padding_mask=padding_mask, return_dict=True)
        decoded = self.decode(encoded.audio_codes, return_dict=True)
        return WavTokenizerOutput(
            audio_values=decoded.audio_values[..., :input_values.size(-1)],
            audio_codes=encoded.audio_codes,
            audio_codes_mask=encoded.audio_codes_mask,
        )
