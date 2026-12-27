# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Speech2Text's Povey-window log mel filterbanks and utterance CMVN."""

import numpy as np
import torch

from ..moonshine.processing import MoonshineProcessor
from ..runtime import SequenceFeatureExtractor
from ..runtime.audio_utils import (
    load_audio,
    make_list_of_audio_chat_template,
    mel_filter_bank,
    spectrogram,
    window_function,
)
from .configuration import Speech2TextConfig


class Speech2TextFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_features", "attention_mask"]

    def __init__(self, feature_size=80, sampling_rate=16000, num_mel_bins=80, padding_value=0.0, dither=0.0,
                 do_ceptral_normalize=True, normalize_means=True, normalize_vars=True, return_attention_mask=True, **kwargs):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value,
                         return_attention_mask=return_attention_mask, **kwargs)
        self.num_mel_bins = num_mel_bins
        self.dither = dither
        self.do_ceptral_normalize = do_ceptral_normalize
        self.normalize_means = normalize_means
        self.normalize_vars = normalize_vars
        self.frame_length = round(sampling_rate * 0.025)
        self.hop_length = round(sampling_rate * 0.01)
        self.fft_length = 1 << (self.frame_length - 1).bit_length()
        self._window = window_function(self.frame_length, "povey", periodic=False)
        self._mel_filters = mel_filter_bank(
            self.fft_length // 2 + 1, num_mel_bins, 20, sampling_rate // 2, sampling_rate,
            mel_scale="kaldi", triangularize_in_mel_space=True,
        )

    def to_dict(self):
        result = super().to_dict()
        for name in ("_window", "_mel_filters", "frame_length", "hop_length", "fft_length"):
            result.pop(name, None)
        return result

    def _extract(self, signal):
        if isinstance(signal, str):
            signal = load_audio(signal, sampling_rate=self.sampling_rate)
        if isinstance(signal, torch.Tensor):
            signal = signal.detach().to(device="cpu", dtype=torch.float32).numpy()
        signal = np.asarray(signal, dtype=np.float32)
        if signal.ndim != 1 or signal.size < self.frame_length:
            raise ValueError(f"Speech2Text needs a mono waveform with at least {self.frame_length} samples")
        return spectrogram(
            signal * 32768, self._window, self.frame_length, self.hop_length, fft_length=self.fft_length,
            power=2.0, center=False, dither=self.dither, preemphasis=0.97, mel_filters=self._mel_filters,
            mel_floor=np.finfo(np.float32).eps, log_mel="log", remove_dc_offset=True,
        ).T

    def __call__(self, audio, *, padding=True, max_length=None, truncation=False, return_attention_mask=None,
                 return_tensors="pt", sampling_rate=None, **kwargs):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Speech2Text expects audio at {self.sampling_rate} Hz")
        if isinstance(audio, (torch.Tensor, np.ndarray)) and audio.ndim == 2:
            signals = list(audio)
        else:
            signals = make_list_of_audio_chat_template(audio)
        if not signals:
            raise ValueError("Supply at least one Speech2Text waveform")
        features = [self._extract(signal) for signal in signals]
        batch = self.pad(
            {"input_features": features}, padding=padding, max_length=max_length, truncation=truncation,
            return_attention_mask=True, return_tensors=None, **kwargs,
        )
        if self.do_ceptral_normalize:
            for index, (values, mask) in enumerate(zip(batch.input_features, batch.attention_mask, strict=True)):
                values = np.asarray(values, dtype=np.float32)
                keep = np.asarray(mask, dtype=bool)
                selected = values[keep].astype(np.float64)
                if selected.size:
                    if self.normalize_means:
                        selected = selected - selected.mean(axis=0)
                    if self.normalize_vars:
                        std = selected.std(axis=0)
                        selected = selected / np.where(std > 0, std, 1.0)
                    values[keep] = selected
                batch.input_features[index] = values
        if not (self.return_attention_mask if return_attention_mask is None else return_attention_mask):
            batch.pop("attention_mask", None)
        return batch.convert_to_tensors(return_tensors)


class Speech2TextProcessor(MoonshineProcessor):
    config_class = Speech2TextConfig
    feature_extractor_class = Speech2TextFeatureExtractor
    model_input_names = Speech2TextFeatureExtractor.model_input_names
