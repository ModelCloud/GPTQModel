# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Offline MiniCPM-o audio preparation from 16 kHz mono PCM."""

from itertools import groupby
from operator import itemgetter

import torch
from torch.nn.utils.rnn import pad_sequence

from .checkpoint_metadata import checkpoint_config
from .whisper_audio import WhisperWaveformProcessor, _pcm_batch, _pcm_float


class MiniCPMOWaveformProcessor:
    """Prepare MiniCPM-o log-Mel chunks and frame lengths grouped by prompt."""

    def __init__(self, config=None):
        values = dict(config or {})
        kind = values.get("feature_extractor_type", "MiniCPMAAudioProcessor")
        if kind not in ("MiniCPMAAudioProcessor", "WhisperFeatureExtractor"):
            raise ValueError("Expected a MiniCPM-o acoustic processor configuration")
        values["feature_extractor_type"] = "WhisperFeatureExtractor"
        self._whisper = WhisperWaveformProcessor(values)

    @classmethod
    def from_checkpoint(cls, directory):
        config = checkpoint_config(directory, "config.json")
        if config.get("model_type") != "minicpmo":
            raise ValueError("Expected a MiniCPM-o checkpoint")
        processor = checkpoint_config(directory, "preprocessor_config.json", optional=True) or {}
        audio = processor.get("audio_processor", {})
        if not isinstance(audio, dict):
            raise ValueError("Expected a MiniCPM-o audio_processor configuration object")
        model_audio = config.get("audio_config") or {}
        bins = model_audio.get("mel_bins", model_audio.get("num_mel_bins", 80))
        if audio.get("feature_size", bins) != bins:
            raise ValueError("MiniCPM-o processor and encoder Mel widths must match")
        return cls({"feature_size": bins} | audio)

    @torch.inference_mode()
    def __call__(self, waveforms, *, sampling_rate, audio_parts=None):
        """Accept one prompt's PCM tensors or a nested batch of prompt recordings."""
        if sampling_rate != self._whisper.sampling_rate:
            raise ValueError(f"Expected PCM at {self._whisper.sampling_rate} Hz")
        if torch.is_tensor(waveforms):
            prompts = [_pcm_batch(waveforms)]
        elif isinstance(waveforms, (tuple, list)):
            prompts = [waveforms] if waveforms and all(torch.is_tensor(pcm) for pcm in waveforms) else waveforms
        else:
            raise ValueError("Expected mono PCM tensors grouped by prompt")
        if audio_parts is None:
            audio_parts = [None] * len(prompts)
        elif len(audio_parts) != len(prompts):
            raise ValueError("Supply one audio_parts row per prompt")

        chunks, counts = [], []
        for recordings, parts in zip(prompts, audio_parts, strict=True):
            if not isinstance(recordings, (torch.Tensor, tuple, list)):
                raise ValueError("Each prompt must contain mono PCM tensors")
            if torch.is_tensor(recordings) or len(recordings):
                recordings = _pcm_batch(recordings)
            if any(not pcm.numel() for pcm in recordings):
                raise ValueError("MiniCPM-o PCM recordings must contain samples")
            if parts is not None:
                if len(parts) != len(recordings):
                    raise ValueError("audio_parts must identify each recording in its prompt")
                recordings = [
                    torch.cat([_pcm_float(pcm) for _, pcm in group])
                    for _, group in groupby(zip(parts, recordings, strict=True), key=itemgetter(0))
                ]
            prompt_chunks = [chunk for pcm in recordings for chunk in pcm.split(self._whisper.samples)]
            chunks.extend(prompt_chunks)
            counts.append(len(prompt_chunks))
        if not chunks:
            return {
                "audio_features": [],
                "audio_feature_lens": [torch.empty(0, dtype=torch.long) for _ in prompts],
            }

        prepared = self._whisper(chunks, sampling_rate=sampling_rate)
        lengths = prepared["attention_mask"].sum(dim=1)
        frames = [
            spectrogram[:, :length].T
            for spectrogram, length in zip(prepared["input_features"], lengths.tolist(), strict=True)
        ]
        return {
            "audio_features": pad_sequence(frames, batch_first=True).transpose(1, 2).contiguous(),
            "audio_feature_lens": list(lengths.split(counts)),
        }
