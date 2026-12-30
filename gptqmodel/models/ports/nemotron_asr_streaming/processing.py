# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch
from torch.nn import functional as F

from ..runtime import BatchFeature
from ..native.parakeet.feature_extraction_parakeet import LOG_ZERO_GUARD_VALUE, ParakeetFeatureExtractor
from ..native.parakeet.processing_parakeet import ParakeetProcessor


class NemotronAsrStreamingFeatureExtractor(ParakeetFeatureExtractor):
    def __init__(self, feature_size=128, mel_filters_dtype="float32", **kwargs):
        super().__init__(feature_size=feature_size, **kwargs)
        if mel_filters_dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("Nemotron mel filter dtype must be float32, float16 or bfloat16.")
        self.mel_filters_dtype = mel_filters_dtype

    def __call__(
        self,
        raw_speech,
        *,
        sampling_rate=None,
        return_tensors=None,
        padding="longest",
        truncation=False,
        max_length=None,
        pad_to_multiple_of=None,
        device="cpu",
        center=True,
        is_last_audio_chunk=False,
        **kwargs,
    ):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Nemotron expects {self.sampling_rate} Hz audio, got {sampling_rate} Hz.")
        if isinstance(raw_speech, (np.ndarray, torch.Tensor)) and raw_speech.ndim == 1:
            raw_speech = [raw_speech]
        elif isinstance(raw_speech, (list, tuple)) and raw_speech and np.isscalar(raw_speech[0]):
            raw_speech = [raw_speech]
        waveforms = [torch.as_tensor(samples, dtype=torch.float32) for samples in raw_speech]
        if not waveforms or any(samples.ndim != 1 or len(samples) == 0 for samples in waveforms):
            raise ValueError("Nemotron expects a nonempty mono waveform for every batch element.")
        audio = BatchFeature({
            "input_features": [samples[:, None] for samples in waveforms],
            "audio_lengths": [len(samples) for samples in waveforms],
        })
        batch = self.pad(
            audio,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            pad_to_multiple_of=pad_to_multiple_of,
            return_tensors="pt",
        )
        samples = batch.input_features[..., 0].to(device)
        lengths = batch.audio_lengths.to(device).clamp(max=samples.size(1))
        if self.preemphasis is not None:
            samples = torch.cat((samples[:, :1], samples[:, 1:] - self.preemphasis * samples[:, :-1]), dim=1)
            samples = samples.masked_fill(torch.arange(samples.size(1), device=device) >= lengths[:, None], 0)
        if is_last_audio_chunk and not center:
            tail = max(self.n_fft // 2 - self.hop_length, 0)
            samples = F.pad(samples, (0, tail))
            lengths = lengths + tail
        if not center and samples.size(1) < self.n_fft:
            raise ValueError("A noninitial Nemotron audio chunk needs enough samples for one STFT window.")
        dtype = getattr(torch, self.mel_filters_dtype)
        window = torch.hann_window(self.win_length, periodic=False, device=device).to(dtype).float()
        spectrum = torch.stft(
            samples,
            self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            pad_mode="constant",
            center=center,
            return_complex=True,
        )
        power = spectrum.abs().square()
        mel = self.mel_filters.to(device=device, dtype=dtype).float() @ power
        features = (mel + LOG_ZERO_GUARD_VALUE).log().transpose(1, 2)
        lengths = lengths // self.hop_length if center else (lengths - self.n_fft) // self.hop_length + 1
        valid = torch.arange(features.size(1), device=device) < lengths[:, None]
        return BatchFeature(
            data={"input_features": features.masked_fill(~valid[..., None], 0), "attention_mask": valid},
            tensor_type=return_tensors,
        )


class NemotronAsrStreamingProcessor(ParakeetProcessor):
    audio_kwargs = {**ParakeetProcessor.audio_kwargs, "padding": "longest"}

    def __init__(
        self,
        feature_extractor,
        tokenizer,
        blank_token="<blank>",
        supported_num_lookahead_tokens=(13, 6, 1, 0),
        default_num_lookahead_tokens=13,
        subsampling_factor=8,
    ):
        super().__init__(feature_extractor, tokenizer, blank_token=blank_token, decoder_type="rnnt")
        self.subsampling_factor = subsampling_factor
        self.supported_num_lookahead_tokens = list(supported_num_lookahead_tokens)
        self.set_num_lookahead_tokens(default_num_lookahead_tokens)

    def set_num_lookahead_tokens(self, lookahead):
        if lookahead not in self.supported_num_lookahead_tokens:
            raise ValueError(f"Nemotron lookahead must be one of {self.supported_num_lookahead_tokens}.")
        self.default_num_lookahead_tokens = lookahead

    @property
    def num_mel_frames_first_audio_chunk(self):
        return 1 + self.subsampling_factor * self.default_num_lookahead_tokens

    @property
    def num_mel_frames_per_audio_chunk(self):
        return self.subsampling_factor * (self.default_num_lookahead_tokens + 1)

    @property
    def num_samples_first_audio_chunk(self):
        extractor = self.feature_extractor
        frames = self.num_mel_frames_first_audio_chunk
        return (frames - 1) * extractor.hop_length + extractor.n_fft // 2

    @property
    def num_samples_per_audio_chunk(self):
        extractor = self.feature_extractor
        frames = self.num_mel_frames_per_audio_chunk
        return (frames - 1) * extractor.hop_length + extractor.n_fft

    def __call__(
        self,
        audio,
        text=None,
        sampling_rate=None,
        *,
        is_streaming=False,
        is_first_audio_chunk=True,
        is_last_audio_chunk=False,
        **kwargs,
    ):
        if not is_streaming and not is_first_audio_chunk:
            raise ValueError("A standalone Nemotron utterance must use a centered STFT.")
        audio_options = {
            **kwargs.pop("audio_kwargs", {}),
            "center": is_first_audio_chunk,
            "is_last_audio_chunk": is_last_audio_chunk,
        }
        result = super().__call__(audio, text=text, sampling_rate=sampling_rate, audio_kwargs=audio_options, **kwargs)
        features = result.input_features
        if is_streaming and is_first_audio_chunk and features.shape[1] == self.num_mel_frames_first_audio_chunk + 1:
            # Centered STFT produces one extra edge frame outside the first chunk.
            features = features[:, :-1]
            result["input_features"] = features
            result["attention_mask"] = result.attention_mask[:, :-1]
        if torch.is_tensor(features):
            result["num_lookahead_tokens"] = torch.full((features.size(0),), self.default_num_lookahead_tokens)
        else:
            result["num_lookahead_tokens"] = self.default_num_lookahead_tokens
        return result
