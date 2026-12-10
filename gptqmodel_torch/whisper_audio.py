# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fixed-segment Whisper preprocessing for local mono PCM tensors."""

import math

import torch

from .checkpoint_metadata import checkpoint_config


def whisper_log_mel(waveform, filters, n_fft, hop_length, dither):
    """Compute Whisper log-Mel features from padded float32 segments."""
    if dither:
        waveform = waveform + dither * torch.randn_like(waveform)
    window = torch.hann_window(n_fft, device=waveform.device, dtype=waveform.dtype)
    spectrum = torch.stft(waveform, n_fft, hop_length, window=window, return_complex=True)
    power = spectrum[..., :-1].abs().square().contiguous()
    logs = (filters.to(waveform).T @ power).clamp_min(1e-10).log10()
    return (torch.maximum(logs, logs.amax(dim=(-2, -1), keepdim=True) - 8) + 4) / 4


def _filters(n_fft, bins, rate):
    # Slaney's linear scale switches to logarithmic spacing at 1 kHz (15 mel).
    step = math.log(6.4) / 27
    mel = torch.linspace(0, 15 + math.log(8) / step, bins + 2, dtype=torch.float64, device="cpu")
    edges = torch.where(mel < 15, mel * (200 / 3), 1000 * ((mel - 15) * step).exp())
    hz = torch.linspace(0, rate // 2, 1 + n_fft // 2, dtype=torch.float64, device="cpu")[:, None]
    rising = (hz - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - hz) / (edges[2:] - edges[1:-1])
    return (torch.minimum(rising, falling).clamp_min(0) * (2 / (edges[2:] - edges[:-2]))).float()


def _pcm_batch(waveform):
    if isinstance(waveform, torch.Tensor):
        if waveform.ndim == 1:
            waveform = (waveform,)
        elif waveform.ndim != 2:
            raise ValueError("Expected one or two PCM tensor dimensions")
    elif not isinstance(waveform, (list, tuple)):
        raise ValueError("Expected mono PCM or a batch of mono PCM tensors")
    if not len(waveform) or not isinstance(waveform[0], torch.Tensor):
        raise ValueError("Expected a nonempty batch of PCM tensors")
    device = waveform[0].device
    if any(not isinstance(pcm, torch.Tensor) or pcm.ndim != 1 or pcm.device != device for pcm in waveform):
        raise ValueError("Each recording must be a mono PCM tensor on the same device")
    return waveform


def _pcm_float(pcm):
    if pcm.dtype == torch.int16:
        return pcm.float() / 32768
    if not pcm.is_floating_point():
        raise ValueError("Expected floating point or int16 PCM")
    return pcm


class WhisperWaveformProcessor:
    """Prepare float PCM (unit amplitude) or signed int16 PCM at the configured rate."""

    def __init__(self, config):
        if config.get("feature_extractor_type") != "WhisperFeatureExtractor":
            raise ValueError("Expected a WhisperFeatureExtractor checkpoint configuration")
        if config.get("padding_side", "right") != "right":
            raise ValueError("Whisper PCM requires right padding")
        self.sampling_rate = config.get("sampling_rate", 16000)
        self.hop_length = config.get("hop_length", 160)
        self.n_fft = config.get("n_fft", 400)
        bins = config.get("feature_size", 80)
        seconds = config.get("chunk_length", 30)
        if any(type(v) is not int or v <= 0 for v in (self.sampling_rate, self.hop_length, self.n_fft, bins, seconds)):
            raise ValueError("Whisper dimensions and chunk length must be positive integers")
        self.samples = seconds * self.sampling_rate
        self.frames = self.samples // self.hop_length
        if self.n_fft % 2 or self.samples <= self.n_fft // 2 or self.frames == 0:
            raise ValueError("Invalid Whisper FFT or segment length")
        if (
            config.get("n_samples", self.samples) != self.samples
            or config.get("nb_max_frames", self.frames) != self.frames
        ):
            raise ValueError("Inconsistent Whisper segment dimensions")
        self.padding = float(config.get("padding_value", 0))
        self.dither = float(config.get("dither", 0))
        if not math.isfinite(self.padding) or not math.isfinite(self.dither) or self.dither < 0:
            raise ValueError("Invalid Whisper padding value or dither")
        self.filters = _filters(self.n_fft, bins, self.sampling_rate)

    @classmethod
    def from_checkpoint(cls, directory):
        processor = checkpoint_config(directory, "processor_config.json", optional=True) or {}
        config = processor.get("feature_extractor")
        if config is None:
            config = checkpoint_config(directory, "preprocessor_config.json")
        if not isinstance(config, dict):
            raise ValueError("Expected a Whisper feature extractor configuration object")
        return cls(config)

    @torch.inference_mode()
    def __call__(self, waveform, *, sampling_rate):
        """Return float32 features and frame masks on the PCM device. A 2D tensor is a batch."""
        if sampling_rate != self.sampling_rate:
            raise ValueError(f"Expected PCM at {self.sampling_rate} Hz")
        waveform = _pcm_batch(waveform)
        device = waveform[0].device
        padded = torch.full((len(waveform), self.samples), self.padding, device=device, dtype=torch.float32)
        lengths = []
        for row, pcm in enumerate(waveform):
            pcm = _pcm_float(pcm[: self.samples])
            padded[row, : pcm.numel()] = pcm
            lengths.append(pcm.numel())
        starts = torch.arange(self.frames, device=device) * self.hop_length
        mask = starts < torch.tensor(lengths, device=device)[:, None]
        return {
            "input_features": whisper_log_mel(padded, self.filters, self.n_fft, self.hop_length, self.dither),
            "attention_mask": mask.int(),
        }
