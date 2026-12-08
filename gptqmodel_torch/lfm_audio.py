# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dense LFM backbones and the streaming log-Mel encoder for Liquid audio models."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .lfm2 import StandaloneLfm2
from .lfm3 import StandaloneLfm3
from .llama import _positive_int
from .outputs import BackboneOutput


class _DenseBackbone:
    backbone_only = True
    dense_projections = True
    accepts_input_ids = False

    def __init__(self, config, bidirectional, window, **options):
        super().__init__({**config, "vocab_size": 1, "tie_word_embeddings": False}, **options)
        self.bidirectional = bidirectional
        if window is not None:
            window = _positive_int(window, "sliding_window")
            self.layer_windows = tuple(
                None if kind == "conv" else window for kind in self.config["layer_types"]
            )
            self.mixed_windows = len(set(self.layer_windows)) > 1
            self.window = None if self.mixed_windows else self.layer_windows[0]
        if bidirectional and any(self.layer_windows):
            raise ValueError("The bidirectional LFM backbone requires full attention")

    @property
    def device(self):
        return self.embedding_norm.weight.device

    @property
    def dtype(self):
        return self.embedding_norm.weight.dtype

    def forward(self, *, inputs_embeds, cache=None, use_cache=False, position_ids=None):
        mask = None
        if self.bidirectional:
            if cache is not None or use_cache:
                raise ValueError("The bidirectional LFM backbone does not support caching")
            length = inputs_embeds.size(1)
            mask = torch.ones((1, 1, length, length), device=inputs_embeds.device, dtype=torch.bool)
        return super().forward(
            inputs_embeds=inputs_embeds, attention_mask=mask, cache=cache,
            use_cache=use_cache, position_ids=position_ids,
        )

    def decoder_output(self, hidden, cache):
        return BackboneOutput(hidden, cache)


class _DenseLfm2(_DenseBackbone, StandaloneLfm2):
    pass


class _DenseLfm3(_DenseBackbone, StandaloneLfm3):
    pass


def dense_lfm_backbone(config, *, bidirectional=False, window=None, omni_rotary=False):
    """Build embedding-only LFM layers with their native, unquantized parameter names."""
    family = config.get("model_type")
    if family == "lfm2":
        return _DenseLfm2(config, bidirectional, window)
    if family == "lfm3":
        return _DenseLfm3(config, bidirectional, window, omni_rotary=omni_rotary)
    raise ValueError(f"Unsupported dense LFM backbone {family!r}")


class _SpectrogramDownsampler(nn.Module):
    stride = 8

    def __init__(self, bins, channels, width):
        super().__init__()
        spatial = {"kernel_size": 3, "stride": 2, "padding": 1}
        self.conv_in = nn.Conv2d(1, channels, **spatial)
        self.conv_mid = nn.Conv2d(channels, channels, groups=channels, **spatial)
        self.lin_mid = nn.Conv2d(channels, channels, 1)
        self.conv_end = nn.Conv2d(channels, channels, groups=channels, **spatial)
        self.lin_end = nn.Conv2d(channels, channels, 1)
        self.lin_out = nn.Conv1d(bins // self.stride * channels, width, 1)

    def forward(self, features, lengths=None):
        x = features[:, None]
        for conv, mix in ((self.conv_in, None), (self.conv_mid, self.lin_mid), (self.conv_end, self.lin_end)):
            if lengths is not None:
                columns = torch.arange(x.size(-1), device=x.device)
                x = x * (columns < lengths[:, None])[:, None, None, :]
                lengths = (lengths + 1) // 2
            x = conv(x)
            x = F.silu(x if mix is None else mix(x))
        return self.lin_out(x.flatten(1, 2)).transpose(1, 2)


@dataclass
class _EncoderState:
    frames: int = 0
    tail: torch.Tensor | None = None
    backbone_cache: object = None
    finished: bool = False


class LfmAudioEncoder(nn.Module):
    """Encode right-padded log-Mel features or append unpadded streaming chunks."""

    def __init__(self, config):
        super().__init__()
        self.num_mel_bins = _positive_int(config.get("num_mel_bins", 128), "num_mel_bins")
        if self.num_mel_bins % _SpectrogramDownsampler.stride:
            raise ValueError("The audio encoder requires a multiple of eight Mel bins")
        channels = _positive_int(config.get("conv_channels", 256), "conv_channels")
        self.width = _positive_int(config.get("hidden_size", 768), "audio encoder hidden_size")
        text = {"model_type": "lfm2", **config["text_config"]}
        if text.get("hidden_size") != self.width:
            raise ValueError("The audio encoder and its LFM backbone must have the same hidden size")
        self.downsample = _SpectrogramDownsampler(self.num_mel_bins, channels, self.width)
        self.lfm = dense_lfm_backbone(text, window=config.get("sliding_window", 32))

    def _features(self, input_features):
        if input_features.ndim != 3 or input_features.size(0) == 0 or input_features.size(1) != self.num_mel_bins:
            raise ValueError(f"Expected input_features of shape (batch, {self.num_mel_bins}, frames)")
        return input_features.to(self.downsample.conv_in.weight)

    def forward(self, input_features, feature_lengths):
        features = self._features(input_features)
        lengths = feature_lengths.to(device=features.device)
        if (
            lengths.shape != (features.size(0),) or lengths.dtype not in (torch.int32, torch.int64)
            or (lengths < 0).any() or (lengths > features.size(-1)).any()
        ):
            raise ValueError("feature_lengths must contain one valid frame count per audio input")
        stride = self.downsample.stride
        encoded_lengths = (lengths + stride - 1) // stride
        if features.size(-1) == 0:
            return features.new_empty((features.size(0), 0, self.width)), encoded_lengths
        x = self.downsample(features, lengths)
        return self.lfm(inputs_embeds=x).last_hidden_state, encoded_lengths

    @torch.no_grad()
    def stream(self, input_features, cache=None, is_final=False):
        if self.training:
            raise ValueError("Audio streaming requires evaluation mode")
        state = _EncoderState() if cache is None else cache
        if state.finished:
            raise ValueError("This audio stream is finalized")
        x = self._features(input_features)
        num_frames = state.frames + x.size(-1)
        if state.tail is not None:
            if state.tail.shape[:2] != x.shape[:2]:
                raise ValueError("Audio stream batch size changed between chunks")
            x = torch.cat((state.tail, x), dim=-1)

        stride = self.downsample.stride
        past = state.backbone_cache.get_seq_length() if state.backbone_cache is not None else 0
        # A frame at i * stride needs stride - 1 spectrogram frames on either side.
        # Emit the final partial frame using the downsampler's ordinary zero-padding.
        produced = (num_frames + (stride - 1 if is_final else 0)) // stride
        start = max(0, past - 1)
        if produced > past:
            encoded = self.downsample(x)[:, past - start : produced - start]
            try:
                result = self.lfm(inputs_embeds=encoded, cache=state.backbone_cache, use_cache=True)
            except Exception:
                state.finished = True
                raise
            encoded, state.backbone_cache = result.last_hidden_state, result.cache
        else:
            encoded = x.new_empty((x.size(0), 0, self.width))
        left = (max(0, produced - 1) - start) * stride
        state.tail = None if is_final else x[..., left:].clone()
        state.frames, state.finished = num_frames, is_final
        return encoded, state
