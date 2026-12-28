# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Stack log-mel and delta frames and delegate text processing to Tokenicer."""

import numpy as np
import torch
from torch.nn import functional as F

from ..runtime import BatchFeature, ProcessorMixin, SequenceFeatureExtractor
from ..runtime.audio_utils import hertz_to_mel, load_audio


class GraniteSpeech5FeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_features", "attention_mask"]

    def __init__(self, num_mel_bins=80, sampling_rate=16000, n_fft=512, win_length=400, hop_length=160,
                 delta_win_length=3, logmel_floor_db=8.0, padding_value=0.0, return_attention_mask=True, **kwargs):
        kwargs.pop("feature_size", None)
        super().__init__(4 * num_mel_bins, sampling_rate, padding_value,
                         return_attention_mask=return_attention_mask, **kwargs)
        if not 0 < win_length <= n_fft or min(num_mel_bins, sampling_rate, hop_length) < 1:
            raise ValueError("Invalid Granite Speech 5 log-mel geometry")
        if delta_win_length < 3 or delta_win_length % 2 == 0:
            raise ValueError("Granite Speech 5 delta windows require an odd length of at least three")
        self.num_mel_bins = num_mel_bins
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.delta_win_length = delta_win_length
        self.logmel_floor_db = logmel_floor_db
        self.window = torch.hann_window(win_length, dtype=torch.float32)
        fft = torch.linspace(0, sampling_rate // 2, n_fft // 2 + 1, dtype=torch.float32).unsqueeze(1)
        mel = torch.linspace(0, float(hertz_to_mel(sampling_rate // 2)), num_mel_bins + 2, dtype=torch.float32)
        edges = 700 * (torch.pow(10.0, mel / 2595) - 1)
        widths = torch.diff(edges)
        up = (fft - edges[:-2]) / widths[:-1]
        down = (edges[2:] - fft) / widths[1:]
        self.mel_filters = torch.minimum(up, down).clamp_min(0)

    def _waveforms(self, audio):
        if isinstance(audio, (np.ndarray, torch.Tensor)):
            clips = list(audio) if audio.ndim > 1 else [audio]
        elif isinstance(audio, (list, tuple)) and audio and not np.isscalar(audio[0]):
            clips = list(audio)
        elif isinstance(audio, (list, tuple)) and audio and isinstance(audio[0], str):
            clips = list(audio)
        else:
            clips = [audio]
        signals = []
        for clip in clips:
            if isinstance(clip, str):
                clip = load_audio(clip, sampling_rate=self.sampling_rate)
            values = torch.as_tensor(clip, dtype=torch.float32, device="cpu").detach()
            if values.ndim == 2:
                values = values.mean(dim=-1)
            if values.ndim != 1 or values.numel() == 0:
                raise ValueError("Granite Speech 5 requires a nonempty waveform or batch of waveforms")
            signals.append(values.numpy()[:, None])
        return signals

    def _logmel(self, values, frames):
        stft = torch.stft(
            values, self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
            window=self.window.to(values.device), return_complex=True,
        )
        power = stft[..., :frames].abs().square().transpose(-2, -1)
        logmel = (power @ self.mel_filters.to(values.device)).clamp_min(1e-10).log10()
        floor = logmel.amax(dim=(-2, -1), keepdim=True) - self.logmel_floor_db
        return torch.maximum(logmel, floor).div(4).add(1)

    def _delta(self, logmel):
        radius = self.delta_win_length // 2
        channels = logmel.transpose(1, 2).contiguous()
        taps = torch.arange(-radius, radius + 1, device=channels.device, dtype=channels.dtype)
        kernel = taps.reshape(1, 1, -1).expand(self.num_mel_bins, 1, -1)
        padded = F.pad(channels, (radius, radius), mode="replicate")
        changes = F.conv1d(padded, kernel, groups=self.num_mel_bins)
        denominator = radius * (radius + 1) * (2 * radius + 1) / 3
        return changes.transpose(1, 2) / denominator

    @torch.no_grad()
    def __call__(self, audio, sampling_rate=None, padding=True, max_length=None, truncation=False,
                 pad_to_multiple_of=None, return_attention_mask=None, return_tensors="pt", device="cpu", **kwargs):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Granite Speech 5 expects audio at {self.sampling_rate} Hz")
        signals = self._waveforms(audio)
        samples = self.pad(
            {"input_features": signals}, padding=padding, max_length=max_length, truncation=truncation,
            return_attention_mask=True, pad_to_multiple_of=pad_to_multiple_of, return_tensors="pt",
        )
        values = samples.input_features.squeeze(-1).to(device=device, dtype=torch.float32)
        samples_per_clip = samples.attention_mask.sum(-1).to(device)
        mel_frames = values.shape[1] // self.hop_length
        frames = mel_frames + mel_frames % 2
        if frames == 0 or values.shape[1] <= self.n_fft // 2:
            raise ValueError("Granite Speech 5 requires enough audio samples for a reflect-padded FFT and one frame")
        values = F.pad(values, (0, max(0, (frames - 1) * self.hop_length + 1 - values.shape[1])))
        mel = self._logmel(values, frames)
        features = torch.cat((mel, self._delta(mel)), dim=-1).reshape(mel.shape[0], frames // 2, self.feature_size)
        data = {"input_features": features}
        keep = self.return_attention_mask if return_attention_mask is None else return_attention_mask
        if keep:
            counts = (samples_per_clip // self.hop_length + 1) // 2
            data["attention_mask"] = (torch.arange(frames // 2, device=features.device) < counts[:, None]).long()
        return BatchFeature(data, tensor_type=return_tensors)


class GraniteSpeech5Processor(ProcessorMixin):
    model_input_names = ["input_features", "attention_mask", "labels"]

    def __init__(self, feature_extractor, tokenizer):
        super().__init__(feature_extractor=feature_extractor, tokenizer=tokenizer)

    def __call__(self, audio, text=None, sampling_rate=None, **kwargs):
        features = super().__call__(audio=audio, text=text, sampling_rate=sampling_rate, **kwargs)
        if text is not None:
            features["labels"] = features.pop("input_ids")
        return features
