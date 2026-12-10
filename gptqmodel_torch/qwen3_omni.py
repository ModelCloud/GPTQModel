# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni thinker with dense audio and vision towers and a packed MoE decoder."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .activations import ACT2FN
from .log_mel_encoder import _AudioLayer, audio_sinusoids
from .mixtral import normalize_expert_index
from .qwen2_5_omni import _audio_chunks, _OmniThinker
from .qwen3_vl import Qwen3VisionTower, _MoeText
from .qwen3_vl_ops import Qwen3OmniMoeVisionPatchMerger
from .qwen_config import qwen3_omni_config


class _SpatialAudioEncoder(nn.Module):
    minimum_frames = 1

    def __init__(self, config, text_width):
        super().__init__()
        width, channels = config["d_model"], config["downsample_hidden_size"]
        self.num_mel_bins = config["num_mel_bins"]
        self.window = config["n_window"]
        self.attention_chunks = config["n_window_infer"] // (2 * self.window)
        self.conv_chunksize = config["conv_chunksize"]
        self.conv2d1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2d2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv2d3 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv_out = nn.Linear(channels * ((self.num_mel_bins + 7) // 8), width, bias=False)
        self.activation = ACT2FN[config["activation_function"]]
        self.layers = nn.ModuleList(
            _AudioLayer(config, self.activation, clamp_overflow_only=False, key_bias=True)
            for _ in range(config["encoder_layers"])
        )
        self.ln_post = nn.LayerNorm(width)
        self.proj1 = nn.Linear(width, width)
        self.proj2 = nn.Linear(width, text_width)

    def token_counts(self, lengths):
        frames = 2 * self.window
        return [(length // frames) * ((frames + 7) // 8) + (length % frames + 7) // 8
                for length in lengths]

    def forward(self, recordings):
        padded, lengths = _audio_chunks(recordings, self.window)
        encoded = []
        for x in padded[:, None].to(self.conv2d1.weight).split(self.conv_chunksize):
            x = F.gelu(self.conv2d1(x))
            x = F.gelu(self.conv2d2(x))
            x = F.gelu(self.conv2d3(x))
            encoded.append(self.conv_out(x.permute(0, 3, 1, 2).flatten(2)))
        x = torch.cat(encoded)
        x = x + audio_sinusoids(x.size(1), x.size(-1), x.device).to(x)
        lengths = [(length + 7) // 8 for length in lengths]
        packed = torch.cat([chunk[:length] for chunk, length in zip(x, lengths, strict=True)])
        window = self.attention_chunks * max(lengths)
        groups = []
        for length in self.token_counts([recording.size(0) for recording in recordings]):
            count, tail = divmod(length, window)
            groups.extend([window] * count)
            if tail:
                groups.append(tail)
        x = pad_sequence(packed.split(groups), batch_first=True)
        valid = torch.arange(x.size(1), device=x.device)[None] < x.new_tensor(groups, dtype=torch.long)[:, None]
        for layer in self.layers:
            x = layer(x, valid[:, None, None])
        return self.proj2(self.activation(self.proj1(self.ln_post(x[valid]))))


class _OmniVisionTower(Qwen3VisionTower):
    merger_class = Qwen3OmniMoeVisionPatchMerger
    deepstack_name = "merger_list"


class StandaloneQwen3OmniMoe(_OmniThinker):
    family = "qwen3_omni_moe"
    configuration = staticmethod(qwen3_omni_config)
    text_class = _MoeText
    audio_class = _SpatialAudioEncoder
    fractional_positions = True
    processor_options = _OmniThinker.processor_options | {"use_audio_in_video"}
    auxiliary_tensor_prefixes = ("talker.", "code2wav.")

    def make_vision(self, config):
        return _OmniVisionTower(config)

    def _visual_features(self, pixels, grid):
        return self.model.visual(pixels, grid)

    def normalize_checkpoint_index(self, index):
        config = self.calibration_decoder.config
        return normalize_expert_index(
            super().normalize_checkpoint_index(index), config["num_local_experts"], config["hidden_size"],
            config["moe_intermediate_size"], self.family, layers="model.language_model.layers",
        )
