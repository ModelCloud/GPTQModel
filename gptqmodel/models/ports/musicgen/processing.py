# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare MusicGen text, continuation audio and Melody chroma features."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ..runtime import BatchFeature, TokenizersBackend


class MusicgenProcessor:
    def __init__(self, tokenizer, settings, melody=False):
        self.tokenizer = tokenizer
        self.settings = settings
        self.melody = melody

    @classmethod
    def from_pretrained(cls, directory, tokenizer=None, config=None, subfolder="", **kwargs):
        path = Path(directory) / subfolder / "preprocessor_config.json"
        settings = json.loads(path.read_text())
        if tokenizer is None:
            tokenizer = TokenizersBackend.from_pretrained(directory, subfolder=subfolder, **kwargs)
        melody = (config.model_type == "musicgen_melody" if config is not None else
                  settings.get("feature_extractor_type") == "MusicgenMelodyFeatureExtractor")
        return cls(tokenizer, settings, melody=melody)

    def save_pretrained(self, directory, **kwargs):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / "preprocessor_config.json").write_text(json.dumps(self.settings, indent=2) + "\n")
        return self.tokenizer.save_pretrained(directory, **kwargs)

    def _chroma(self, audio):
        n_fft = self.settings["n_fft"]
        hop = self.settings["hop_length"]
        rate = self.settings["sampling_rate"]
        classes = self.settings["feature_size"]
        audio = audio.mean(dim=1)
        if audio.shape[-1] <= n_fft // 2:
            audio = F.pad(audio, (0, n_fft // 2 + 1 - audio.shape[-1]))
        window = torch.hann_window(n_fft, device=audio.device)
        spec = torch.stft(audio, n_fft, hop_length=hop, window=window, return_complex=True).abs().square()
        freqs = torch.arange(1, n_fft, device=audio.device, dtype=audio.dtype) * (rate / n_fft)
        pitch = classes * torch.log2(freqs / 27.5)
        pitch = torch.cat((pitch[:1] - 1.5 * classes, pitch))
        widths = F.pad(pitch.diff().clamp_min(1), (0, 1), value=1)
        tones = torch.arange(classes, device=audio.device, dtype=audio.dtype)
        distance = (pitch[None] - tones[:, None] + classes / 2) % classes - classes / 2
        filters = F.normalize(torch.exp(-0.5 * (2 * distance / widths).square()), dim=0)
        filters *= torch.exp(-0.5 * ((pitch / classes - 5) / 2).square())
        filters = filters.roll(-3, dims=0)[..., :n_fft // 2 + 1]
        chroma = (filters @ spec).transpose(1, 2)
        return F.one_hot(chroma.argmax(dim=-1), num_classes=classes).to(audio.dtype)

    def __call__(self, text=None, audio=None, *, sampling_rate=32000):
        result = BatchFeature(dict(self.tokenizer(text, padding=True, return_tensors="pt")) if text is not None else {})
        if audio is None:
            return result
        if sampling_rate != self.settings["sampling_rate"]:
            raise ValueError(f"Expected {self.settings['sampling_rate']} Hz audio")
        values = torch.as_tensor(audio, dtype=torch.float32)
        if values.ndim == 1:
            values = values[None, None]
        elif values.ndim == 2:
            values = values[:, None]
        if values.ndim != 3 or values.shape[1] not in (1, 2) or values.shape[-1] == 0:
            raise ValueError("Expected waveforms with shape [samples], [batch, samples] or [batch, channels, samples]")
        if self.melody:
            target = self.settings["n_samples"]
            values = values[..., :target]
            extra = (-values.shape[-1]) % self.settings["hop_length"]
            values = F.pad(values, (0, extra))
            result["input_features"] = self._chroma(values)
        else:
            result["input_values"] = values
        return result
