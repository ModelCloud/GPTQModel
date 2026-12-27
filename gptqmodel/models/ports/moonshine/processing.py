# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare mono Moonshine waveforms with the package-owned tokenizer."""

from pathlib import Path

import numpy as np
import torch

from ..runtime import ProcessorMixin, SequenceFeatureExtractor
from ..runtime.audio_utils import load_audio, make_list_of_audio_chat_template
from .configuration import MIN_WAVEFORM_SAMPLES, MoonshineConfig


class MoonshineFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_values", "attention_mask"]

    def __init__(self, feature_size=1, sampling_rate=16000, padding_value=0.0, return_attention_mask=True,
                 do_normalize=False, **kwargs):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value,
                         return_attention_mask=return_attention_mask, **kwargs)
        self.do_normalize = do_normalize

    def __call__(self, audio, sampling_rate=None, padding=True, max_length=None, truncation=False,
                 return_attention_mask=None, return_tensors="pt", **kwargs):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Moonshine expects audio at {self.sampling_rate} Hz")
        if isinstance(audio, (np.ndarray, torch.Tensor)) and audio.ndim == 2:
            waveforms = list(audio)
        else:
            waveforms = make_list_of_audio_chat_template(audio)
        signals = []
        for waveform in waveforms:
            if isinstance(waveform, str):
                waveform = load_audio(waveform, sampling_rate=self.sampling_rate)
            if isinstance(waveform, torch.Tensor):
                waveform = waveform.detach().to(device="cpu", dtype=torch.float32).numpy()
            values = np.asarray(waveform, dtype=np.float32)
            if truncation and max_length is not None:
                values = values[:max_length]
            if values.ndim != 1 or values.size < MIN_WAVEFORM_SAMPLES:
                raise ValueError(f"Moonshine expects a mono waveform with at least {MIN_WAVEFORM_SAMPLES} samples")
            if self.do_normalize:
                values = (values - values.mean()) / np.sqrt(values.var() + 1e-7)
            signals.append(values)
        return self.pad(
            {"input_values": signals}, padding=padding, max_length=max_length, truncation=truncation,
            return_attention_mask=return_attention_mask, return_tensors=return_tensors, **kwargs,
        )


class MoonshineProcessor(ProcessorMixin):
    model_input_names = MoonshineFeatureExtractor.model_input_names

    def __init__(self, feature_extractor, tokenizer):
        super().__init__(feature_extractor=feature_extractor, tokenizer=tokenizer)

    @classmethod
    def load(cls, directory, tokenizer=None, config=None, subfolder="", **kwargs):
        from ....utils.hf import load_hf_tokenizer

        root = Path(directory) / subfolder
        if tokenizer is None:
            if config is None:
                config = MoonshineConfig.load(root, **kwargs)
            tokenizer = load_hf_tokenizer(root, model_config=config, **kwargs)
        extractor = MoonshineFeatureExtractor.load(root, **kwargs)
        return cls(extractor, tokenizer)

    def save(self, directory, **kwargs):
        self.feature_extractor.save(directory)
        return self.tokenizer.save(directory, **kwargs)

    def __call__(self, audio=None, text=None, padding=True, return_tensors="pt", **kwargs):
        if audio is None:
            if text is None:
                raise ValueError("Supply Moonshine audio or transcript text")
            return self.tokenizer(text, padding=padding, return_tensors=return_tensors, **kwargs)
        batch = self.feature_extractor(audio, padding=padding, return_tensors=return_tensors, **kwargs)
        if text is not None:
            transcript = self.tokenizer(text, padding=padding, return_tensors="pt")
            labels = transcript.input_ids.masked_fill(transcript.attention_mask == 0, -100)
            if labels.shape[0] != len(batch.input_values):
                raise ValueError("Supply one transcript per Moonshine waveform")
            batch["labels"] = labels if return_tensors == "pt" else labels.tolist()
        return batch

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)
