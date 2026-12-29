# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fixed-size log mel inputs for the AudioSet classifier."""

import numpy as np
import torch

from ..runtime import BatchFeature, ProcessorMixin, SequenceFeatureExtractor
from ..runtime.audio_utils import make_list_of_audio_chat_template, mel_filter_bank, spectrogram, window_function


class ASTFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_values"]

    def __init__(self, feature_size=1, sampling_rate=16000, num_mel_bins=128, padding_value=0.0,
                 max_length=1024, mean=-4.2677393, std=4.5689974, do_normalize=True, **kwargs):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value, **kwargs)
        self.num_mel_bins = num_mel_bins
        self.max_length = max_length
        self.mean = mean
        self.std = std
        self.do_normalize = do_normalize
        if sampling_rate != 16000 or min(num_mel_bins, max_length, std) <= 0:
            raise ValueError("AST requires 16 kHz audio, positive feature dimensions and standard deviation")

    def __call__(self, audio, *, sampling_rate=None, return_tensors="pt", **kwargs):
        if sampling_rate not in (None, self.sampling_rate):
            raise ValueError("AST expects 16000 Hz audio")
        signals = list(audio) if getattr(audio, "ndim", None) == 2 else make_list_of_audio_chat_template(audio)
        if not signals:
            raise ValueError("AST requires at least one waveform")
        window = window_function(400, "hann", periodic=False)
        filters = mel_filter_bank(
            257, self.num_mel_bins, 20, 8000, self.sampling_rate, mel_scale="kaldi", triangularize_in_mel_space=True,
        )
        batch = np.full((len(signals), self.max_length, self.num_mel_bins), self.padding_value, dtype=np.float32)
        for index, signal in enumerate(signals):
            if isinstance(signal, torch.Tensor):
                signal = signal.detach().cpu().float().numpy()
            signal = np.asarray(signal, dtype=np.float32)
            if signal.ndim != 1 or signal.size < 400:
                raise ValueError("AST requires a mono waveform of at least 400 samples")
            features = spectrogram(
                signal[:400 + 160 * (self.max_length - 1)], window, 400, 160, fft_length=512,
                power=2.0, center=False, preemphasis=0.97, mel_filters=filters,
                mel_floor=np.finfo(np.float32).eps, log_mel="log", remove_dc_offset=True,
            ).T
            batch[index, :len(features)] = features
        if self.do_normalize:
            batch = (batch - self.mean) / (2 * self.std)
        return BatchFeature({"input_values": batch}, tensor_type=return_tensors)


class ASTProcessor(ProcessorMixin):
    model_input_names = ["input_values"]

    def __init__(self, feature_extractor):
        super().__init__(feature_extractor=feature_extractor)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(ASTFeatureExtractor.load(src, **kwargs))

    def save(self, dst, **kwargs):
        return self.feature_extractor.save(dst, **kwargs)

    def __call__(self, audio, **kwargs):
        return self.feature_extractor(audio, **kwargs)
