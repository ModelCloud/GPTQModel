# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compute LASR log-mel frames and pass transcripts through Tokenicer."""

import numpy as np
import torch

from ..moonshine.processing import MoonshineProcessor
from ..runtime import BatchFeature, SequenceFeatureExtractor
from ..runtime.audio_utils import (
    _create_triangular_filter_bank,
    hertz_to_mel,
    load_audio,
    make_list_of_audio_chat_template,
)
from .configuration import LasrCTCConfig


class LasrFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_features", "attention_mask"]

    def __init__(self, feature_size=128, sampling_rate=16000, hop_length=160, n_fft=512, win_length=400,
                 padding_value=0.0, **kwargs):
        super().__init__(feature_size, sampling_rate, padding_value, **kwargs)
        if not 0 < win_length <= n_fft or hop_length <= 0 or sampling_rate <= 0:
            raise ValueError("Invalid LASR waveform frame geometry")
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.win_length = win_length
        bins = np.linspace(0, sampling_rate / 2, n_fft // 2 + 1)[1:]
        mel_bins = hertz_to_mel(bins, mel_scale="kaldi")
        mel_edges = np.linspace(
            hertz_to_mel(125.0, mel_scale="kaldi"), hertz_to_mel(7500.0, mel_scale="kaldi"), feature_size + 2,
        )
        # The LASR frontend excludes the spectrogram DC bin.
        self.mel_filters = torch.from_numpy(np.pad(
            _create_triangular_filter_bank(mel_bins, mel_edges), ((1, 0), (0, 0)),
        ))

    def __call__(self, audio, sampling_rate=None, padding=True, max_length=None, truncation=False,
                 pad_to_multiple_of=None, return_attention_mask=None, return_tensors="pt", device="cpu", **kwargs):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"LASR expects audio at {self.sampling_rate} Hz")
        waveforms = (list(audio) if isinstance(audio, (np.ndarray, torch.Tensor)) and audio.ndim == 2
                     else make_list_of_audio_chat_template(audio))
        if not waveforms:
            raise ValueError("Supply at least one LASR waveform")
        signals = []
        for waveform in waveforms:
            if isinstance(waveform, str):
                waveform = load_audio(waveform, sampling_rate=self.sampling_rate)
            if isinstance(waveform, torch.Tensor):
                waveform = waveform.detach().to(device="cpu", dtype=torch.float32).numpy()
            signal = np.asarray(waveform, dtype=np.float32)
            if signal.ndim != 1 or not signal.size:
                raise ValueError("LASR expects a nonempty mono waveform")
            signals.append(signal[:, None])

        keep = self.return_attention_mask if return_attention_mask is None else return_attention_mask
        samples = self.pad(
            {"input_features": signals}, padding=padding, max_length=max_length, truncation=truncation,
            return_attention_mask=keep, pad_to_multiple_of=pad_to_multiple_of, return_tensors="pt",
        )
        sample_values = samples.input_features.squeeze(-1).to(device=device, dtype=torch.float64)
        if sample_values.size(-1) < self.win_length:
            raise ValueError(f"LASR requires at least {self.win_length} audio samples")
        window = torch.hann_window(self.win_length, periodic=False, device=device, dtype=torch.float64)
        frames = sample_values.unfold(-1, self.win_length, self.hop_length)
        power = torch.fft.rfft(frames * window, n=self.n_fft).abs().square()
        features = (power @ self.mel_filters.to(device)).clamp_min(1e-5).log().float()
        batch = {"input_features": features}
        if keep:
            batch["attention_mask"] = samples.attention_mask[:, self.win_length - 1::self.hop_length].to(
                device=device, dtype=torch.bool,
            )
        return BatchFeature(batch, tensor_type=return_tensors)


class LasrProcessor(MoonshineProcessor):
    config_class = LasrCTCConfig
    feature_extractor_class = LasrFeatureExtractor
    model_input_names = LasrFeatureExtractor.model_input_names

    @classmethod
    def load(cls, src, tokenizer=None, config=None, **kwargs):
        from ....utils.hf import load_hf_tokenizer

        if tokenizer is None:
            if config is None:
                config = cls.config_class.load(src, **kwargs)
            tokenizer = load_hf_tokenizer(src, model_config=config, **kwargs)
        return cls(cls.feature_extractor_class.load(src, **kwargs), tokenizer)
