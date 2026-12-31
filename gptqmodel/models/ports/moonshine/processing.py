# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare mono Moonshine waveforms with the package-owned tokenizer."""

from pathlib import Path

import numpy as np
import torch

from ...processing import save_tokenizer
from ..runtime import BatchFeature, ProcessorMixin, SequenceFeatureExtractor
from ..runtime.audio_utils import load_audio, make_list_of_audio_chat_template
from .configuration import MoonshineConfig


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
        if not waveforms:
            raise ValueError("Supply at least one Moonshine waveform")
        signals = []
        for waveform in waveforms:
            if isinstance(waveform, str):
                waveform = load_audio(waveform, sampling_rate=self.sampling_rate)
            if isinstance(waveform, torch.Tensor):
                waveform = waveform.detach().to(device="cpu", dtype=torch.float32).numpy()
            values = np.asarray(waveform, dtype=np.float32)
            if truncation and max_length is not None:
                values = values[:max_length]
            if values.ndim != 1 or not values.size:
                raise ValueError("Moonshine expects a nonempty mono waveform")
            if self.do_normalize:
                values = (values - values.mean()) / np.sqrt(values.var() + 1e-7)
            signals.append(values)
        return self.pad(
            {"input_values": signals}, padding=padding, max_length=max_length, truncation=truncation,
            return_attention_mask=return_attention_mask, return_tensors=return_tensors, **kwargs,
        )


class MoonshineProcessor(ProcessorMixin):
    model_input_names = MoonshineFeatureExtractor.model_input_names
    config_class = MoonshineConfig
    feature_extractor_class = MoonshineFeatureExtractor

    def __init__(self, feature_extractor, tokenizer):
        super().__init__(feature_extractor=feature_extractor, tokenizer=tokenizer)

    @classmethod
    def load(cls, src, tokenizer=None, config=None, subfolder="", **kwargs):
        from ....utils.loading import load_tokenizer

        root = Path(src) / subfolder
        if tokenizer is None:
            if config is None:
                config = cls.config_class.load(root, **kwargs)
            tokenizer = load_tokenizer(root, model_config=config, **kwargs)
        extractor = cls.feature_extractor_class.load(root, **kwargs)
        return cls(extractor, tokenizer)

    def save(self, dst, **kwargs):
        self.feature_extractor.save(dst)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, audio=None, text=None, padding=True, return_tensors="pt", **kwargs):
        if audio is None:
            if text is None:
                raise ValueError("Supply audio or transcript text")
            return self.tokenizer(text, padding=padding, return_tensors=return_tensors, **kwargs)
        batch = self.feature_extractor(audio, padding=padding, return_tensors=return_tensors, **kwargs)
        if text is not None:
            prompts = [text] if isinstance(text, str) else text
            transcript = self.tokenizer(prompts, padding=padding, return_tensors=None)
            if len(transcript.input_ids) != len(batch[self.model_input_names[0]]):
                raise ValueError("Supply one transcript per waveform")
            labels = [
                [token if keep else -100 for token, keep in zip(ids, mask, strict=True)]
                for ids, mask in zip(transcript.input_ids, transcript.attention_mask, strict=True)
            ]
            batch["labels"] = BatchFeature({"labels": labels}, tensor_type=return_tensors).labels
        return batch

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)
