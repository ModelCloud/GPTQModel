# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone log-mel preparation for mono LFM3-Omni input speech."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .checkpoint_metadata import checkpoint_config
from .whisper_audio import _filters


@dataclass
class _WaveformStream:
    tail: torch.Tensor | None = None
    started: bool = False
    finished: bool = False


class Lfm3OmniWaveformProcessor:
    """Prepare the frame tensors passed with LFM3-Omni's audio placeholders."""

    def __init__(self, config):
        if config.get("feature_extractor_type") != "Lfm3OmniFeatureExtractor":
            raise ValueError("Expected an LFM3-Omni feature extractor configuration")
        self.sampling_rate = config.get("sampling_rate", 16000)
        self.bins = config.get("feature_size", 128)
        self.fft = config.get("n_fft", 400)
        self.window = config.get("win_length", self.fft)
        self.hop = config.get("hop_length", 160)
        dimensions = (self.bins, self.fft, self.window, self.hop)
        if any(type(value) is not int or value < 1 for value in dimensions):
            raise ValueError("LFM3-Omni log-mel dimensions must be positive integers")
        if (self.sampling_rate != 16000 or self.fft % 2 or self.window > self.fft or self.hop > self.fft
                or config.get("padding_side", "right") != "right" or config.get("encoder_stride", 8) != 8):
            raise ValueError("LFM3-Omni requires 16 kHz PCM, right padding and stride-eight audio encoding")
        self.floor = float(config.get("log_floor", -12))
        self.offset = float(config.get("normalization_offset", 4))
        self.divisor = float(config.get("normalization_divisor", 4))
        self.padding = float(config.get("padding_value", 0))
        if self.divisor <= 0 or not all(math.isfinite(v) for v in (self.floor, self.offset, self.divisor, self.padding)):
            raise ValueError("Invalid LFM3-Omni log-mel normalization")
        self.filters = _filters(self.fft, self.bins, self.sampling_rate)

    @classmethod
    def from_checkpoint(cls, directory):
        config = checkpoint_config(directory, "processor_config.json").get("feature_extractor")
        if not isinstance(config, dict):
            raise ValueError("Checkpoint has no LFM3-Omni feature_extractor configuration")
        return cls(config)

    @torch.inference_mode()
    def stream(self, pcm, *, sampling_rate, cache=None, is_final=False):
        if sampling_rate != self.sampling_rate:
            raise ValueError(f"Expected PCM at {self.sampling_rate} Hz")
        if not isinstance(pcm, torch.Tensor) or pcm.ndim != 1:
            raise ValueError("Expected a one-dimensional mono PCM tensor")
        if pcm.dtype == torch.int16:
            pcm = pcm.float() / 32768
        elif pcm.is_floating_point():
            pcm = pcm.float()
        else:
            raise ValueError("Expected unit-amplitude floating point or signed int16 PCM")
        if cache is None:
            cache = _WaveformStream()
        if cache.finished:
            raise ValueError("Waveform stream is finalized")
        samples = pcm if cache.tail is None else torch.cat((cache.tail, pcm))
        excess = samples.numel() - self.fft
        if is_final:
            frames = max(int(not cache.started), 1 - ((-excess) // self.hop))
        else:
            frames = max(0, 1 + excess // self.hop)
        if frames:
            size = self.fft + self.hop * (frames - 1)
            segment = F.pad(samples, (0, size - samples.numel())) if size > samples.numel() else samples
            window = torch.hann_window(self.window, device=pcm.device, dtype=pcm.dtype)
            power = torch.stft(segment, self.fft, self.hop, self.window, window, center=False,
                               return_complex=True).abs().square()
            logs = (self.filters.to(pcm).T @ power).log10().clamp_min(self.floor)
            features = (logs + self.offset) / self.divisor
        else:
            features = pcm.new_empty((self.bins, 0))
        cache.tail = None if is_final else samples[frames * self.hop:].clone()
        cache.started |= bool(frames)
        cache.finished = is_final
        return {"input_features": features[None], "feature_attention_mask": torch.ones(
            (1, frames), device=pcm.device, dtype=torch.long,
        )}, cache

    @torch.inference_mode()
    def __call__(self, pcm, *, sampling_rate):
        if isinstance(pcm, torch.Tensor):
            if pcm.ndim == 1:
                pcm = (pcm,)
            elif pcm.ndim != 2:
                raise ValueError("Expected one mono PCM tensor or a batch of mono PCM tensors")
        if not isinstance(pcm, (torch.Tensor, tuple, list)) or len(pcm) == 0:
            raise ValueError("Expected a nonempty batch of mono PCM tensors")
        features = [self.stream(clip, sampling_rate=sampling_rate, is_final=True)[0]["input_features"][0] for clip in pcm]
        longest = max(feature.size(-1) for feature in features)
        mask = torch.arange(longest, device=features[0].device)[None] < torch.tensor(
            [feature.size(-1) for feature in features], device=features[0].device,
        )[:, None]
        padded = torch.stack([F.pad(feature, (0, longest - feature.size(-1)), value=self.padding) for feature in features])
        return {"input_features": padded, "feature_attention_mask": mask.long()}
