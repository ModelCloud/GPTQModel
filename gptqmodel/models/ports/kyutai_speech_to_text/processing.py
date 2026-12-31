# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Waveform framing for Kyutai speech recognition."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ....utils.hub import cached_file
from ...processing import save_tokenizer
from ..native.auto import NativeTokenizer
from ..runtime import BatchFeature, ProcessorMixin, safe_load_json_file


class KyutaiSpeechToTextProcessor(ProcessorMixin):
    model_input_names = ["input_values", "padding_mask"]

    def __init__(self, tokenizer, settings):
        super().__init__(tokenizer=tokenizer)
        self.settings = dict(settings)
        self.sampling_rate = settings.get("sampling_rate", 24000)
        self.prefix_samples = int(settings.get("audio_silence_prefix_seconds", 1.0) * self.sampling_rate)
        self.suffix_samples = int((settings.get("audio_delay_seconds", 2.5) + 1.0) * self.sampling_rate)
        if settings.get("feature_size", 1) != 1 or settings.get("padding_side", "right") != "right":
            raise ValueError("Kyutai STT requires mono audio with right padding")

    @classmethod
    def load(cls, src, tokenizer=None, auth=None, subfolder="", **kwargs):
        options = {key: kwargs[key] for key in ("revision", "cache_dir", "local_files_only", "token") if key in kwargs}
        if auth is not None:
            options["token"] = auth
        path = cached_file(src, "preprocessor_config.json", subfolder=subfolder, **options)
        settings = safe_load_json_file(path)
        if tokenizer is None:
            tokenizer = NativeTokenizer.load(src, subfolder=subfolder, auth=auth, **kwargs)
        return cls(tokenizer, settings)

    def save(self, dst, **kwargs):
        target = Path(dst)
        target.mkdir(parents=True, exist_ok=True)
        (target / "preprocessor_config.json").write_text(json.dumps(self.settings, indent=2) + "\n", encoding="utf-8")
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, audio, *, sampling_rate=None, return_tensors="pt"):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Kyutai STT expects {self.sampling_rate} Hz audio")
        if audio is None or not len(audio):
            raise ValueError("Kyutai STT requires a nonempty waveform")
        if np.isscalar(audio[0]) or getattr(audio[0], "ndim", None) == 0:
            audio = [audio]
        clips = [torch.as_tensor(clip, dtype=torch.float32) for clip in audio]
        if any(clip.ndim != 1 or clip.numel() == 0 for clip in clips):
            raise ValueError("Kyutai STT expects one-dimensional mono waveforms")
        padded = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True)
        mask = torch.arange(padded.shape[-1], device=padded.device) < torch.tensor(
            [clip.numel() for clip in clips], device=padded.device
        ).unsqueeze(1)
        pads = (self.prefix_samples, self.suffix_samples)
        return BatchFeature({"input_values": F.pad(padded, pads).unsqueeze(1),
                             "padding_mask": F.pad(mask.int(), pads)}, tensor_type=return_tensors)

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(ids, **kwargs)

    def batch_decode(self, ids, **kwargs):
        return self.tokenizer.batch_decode(ids, **kwargs)
