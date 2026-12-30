# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare Wav2Vec2 waveforms and attach the Tokenicer transcript provider."""

import numpy as np
import torch

from ..audio_processing import AudioFeatureProcessor
from ..moonshine.processing import MoonshineProcessor
from ..runtime import BatchFeature, SequenceFeatureExtractor
from ..runtime.audio_utils import load_audio, make_list_of_audio_chat_template
from .configuration import Wav2Vec2Config


class Wav2Vec2FeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_values", "attention_mask"]
    audio_model_name = "Wav2Vec2"

    def __init__(self, feature_size=1, sampling_rate=16000, padding_value=0.0, return_attention_mask=False,
                 do_normalize=True, **kwargs):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value,
                         return_attention_mask=return_attention_mask, **kwargs)
        self.do_normalize = do_normalize

    def __call__(self, audio, sampling_rate=None, padding=True, max_length=None, truncation=False,
                 return_attention_mask=None, return_tensors="pt", **kwargs):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"{self.audio_model_name} expects audio at {self.sampling_rate} Hz")
        if isinstance(audio, (np.ndarray, torch.Tensor)) and audio.ndim == 2:
            waveforms = list(audio)
        else:
            waveforms = make_list_of_audio_chat_template(audio)
        if not waveforms:
            raise ValueError(f"Supply at least one {self.audio_model_name} waveform")

        signals = []
        for waveform in waveforms:
            if isinstance(waveform, str):
                waveform = load_audio(waveform, sampling_rate=self.sampling_rate)
            if isinstance(waveform, torch.Tensor):
                waveform = waveform.detach().to(device="cpu", dtype=torch.float32).numpy()
            signal = np.asarray(waveform, dtype=np.float32)
            if signal.ndim != 1 or not signal.size:
                raise ValueError(f"{self.audio_model_name} expects a nonempty mono waveform")
            signals.append(signal)
        padded = self.pad(
            {"input_values": signals}, padding=padding, max_length=max_length, truncation=truncation,
            return_attention_mask=return_attention_mask, return_tensors=None, **kwargs,
        )
        if self.do_normalize:
            masks = padded.get("attention_mask")
            normalized = []
            for index, signal in enumerate(padded.input_values):
                if masks is None:
                    normalized.append((signal - signal.mean()) / np.sqrt(signal.var() + 1e-7))
                else:
                    keep = np.asarray(masks[index], dtype=bool)
                    valid = signal[keep]
                    result = np.full_like(signal, self.padding_value)
                    if valid.size:
                        result[keep] = (valid - valid.mean()) / np.sqrt(valid.var() + 1e-7)
                    normalized.append(result)
            padded["input_values"] = normalized
        return BatchFeature(padded, tensor_type=return_tensors)


class Wav2Vec2Processor(MoonshineProcessor):
    model_input_names = Wav2Vec2FeatureExtractor.model_input_names
    config_class = Wav2Vec2Config
    feature_extractor_class = Wav2Vec2FeatureExtractor


class Wav2Vec2AudioProcessor(AudioFeatureProcessor):
    feature_extractor_class = Wav2Vec2FeatureExtractor
    model_input_names = Wav2Vec2FeatureExtractor.model_input_names
