# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Waveform framing and transcript prompts for Voxtral Realtime."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ....utils.hub import cached_file
from ...processing import save_tokenizer
from ..native.auto import NativeTokenizer
from ..runtime import BatchFeature, ProcessorMixin, safe_load_json_file
from ..runtime.audio_utils import mel_filter_bank


class VoxtralRealtimeProcessor(ProcessorMixin):
    model_input_names = ["input_ids", "attention_mask", "input_features", "num_delay_tokens"]

    def __init__(self, tokenizer, settings):
        super().__init__(tokenizer=tokenizer)
        self.settings = settings
        features = settings["feature_extractor"]
        audio = settings.get("audio", {})
        self.sampling_rate = features["sampling_rate"]
        self.feature_size = features["feature_size"]
        self.n_fft = features["n_fft"]
        self.hop_length = features["hop_length"]
        self.win_length = features["win_length"]
        self.log_mel_max = features.get("global_log_mel_max", 1.5)
        frame_rate = audio.get("frame_rate", 12.5)
        self.raw_audio_length_per_tok = int(self.sampling_rate / frame_rate)
        self.audio_length_per_tok = self.raw_audio_length_per_tok // self.hop_length
        self.num_delay_tokens = round(audio.get("transcription_delay_ms", 480) * frame_rate / 1000)
        self.num_left_pad_tokens = audio.get("streaming_n_left_pad_tokens", 32)
        self.num_right_pad_tokens = self.num_delay_tokens + 11
        self.window = torch.hann_window(self.win_length, dtype=torch.float32)
        self.mel_filters = torch.from_numpy(mel_filter_bank(
            1 + self.n_fft // 2, self.feature_size, 0, self.sampling_rate / 2, self.sampling_rate,
            norm="slaney", mel_scale="slaney",
        )).float().T
        self.bos_token_id = tokenizer.convert_tokens_to_ids("<s>")
        self.stream_pad_id = tokenizer.convert_tokens_to_ids("[STREAMING_PAD]")
        if any(token_id is None or token_id == tokenizer.unk_token_id
               for token_id in (self.bos_token_id, self.stream_pad_id)):
            raise ValueError("The Voxtral Realtime tokenizer requires <s> and [STREAMING_PAD]")

    @property
    def num_samples_first_audio_chunk(self):
        return (self.num_delay_tokens + 1) * self.raw_audio_length_per_tok - self.hop_length + self.n_fft // 2

    @property
    def num_samples_per_audio_chunk(self):
        return self.raw_audio_length_per_tok + self.n_fft

    @classmethod
    def load(cls, src, tokenizer=None, config=None, auth=None, subfolder="", **kwargs):
        selection = {key: kwargs[key] for key in ("revision", "cache_dir", "local_files_only", "token") if key in kwargs}
        selection["subfolder"] = subfolder
        if auth is not None:
            selection["token"] = auth
        path = cached_file(src, "processor_config.json", **selection)
        settings = safe_load_json_file(path)
        if "audio" not in settings:
            path = cached_file(src, "tekken.json", _raise_exceptions_for_missing_entries=False, **selection)
            if path is not None:
                # Tekken's audio timing is checkpoint metadata. Tokenicer owns the text graph.
                settings["audio"] = safe_load_json_file(path)["audio"]
        if tokenizer is None:
            tokenizer = NativeTokenizer.load(src, subfolder=subfolder, auth=auth, **kwargs)
        processor = cls(tokenizer, settings)
        if config is not None and (processor.feature_size != config.audio_config.num_mel_bins
                                   or processor.audio_length_per_tok != config.audio_length_per_tok):
            raise ValueError("The Voxtral Realtime audio settings do not match the model")
        return processor

    def save(self, dst, **kwargs):
        root = Path(dst)
        root.mkdir(parents=True, exist_ok=True)
        (root / "processor_config.json").write_text(json.dumps(self.settings, indent=2) + "\n", encoding="utf-8")
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def _waveforms(self, audio):
        if audio is None or not len(audio):
            raise ValueError("Supply nonempty Voxtral Realtime audio")
        if np.isscalar(audio[0]) or getattr(audio[0], "ndim", None) == 0:
            audio = [audio]
        waveforms = [torch.as_tensor(clip, dtype=torch.float32, device="cpu") for clip in audio]
        if any(clip.ndim != 1 or not clip.numel() for clip in waveforms):
            raise ValueError("Supply nonempty mono waveforms")
        return waveforms

    def __call__(self, audio, *, sampling_rate=None, is_streaming=False, is_first_audio_chunk=True,
                 return_tensors="pt"):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Expected {self.sampling_rate} Hz audio")
        if not is_streaming and not is_first_audio_chunk:
            raise ValueError("An offline request must begin at the start of the waveform")
        clips = self._waveforms(audio)
        frames_per_token = self.raw_audio_length_per_tok
        left = self.num_left_pad_tokens * frames_per_token if is_first_audio_chunk else 0
        if is_streaming:
            expected = self.num_samples_first_audio_chunk if is_first_audio_chunk else self.num_samples_per_audio_chunk
            if any(clip.numel() != expected for clip in clips):
                raise ValueError(f"Expected {expected} waveform samples for this Voxtral Realtime chunk")
            clips = [F.pad(clip, (left, 0)) for clip in clips]
        else:
            silence = self.num_right_pad_tokens * frames_per_token
            # Offline requests are defined over signed PCM16 waveform samples.
            clips = [
                F.pad((clip * 32768).floor().clamp(-32768, 32767) / 32768,
                      (left, silence + (-clip.numel() % frames_per_token)))
                for clip in clips
            ]
        waveform = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True)
        spectrum = torch.stft(waveform, self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
                              window=self.window, center=is_first_audio_chunk, return_complex=True)
        energies = self.mel_filters @ spectrum[..., :-1].abs().square()
        log_mel = energies.clamp_min(1e-10).log10()
        maximum = log_mel.amax(dim=(-1, -2), keepdim=True) if self.log_mel_max is None else self.log_mel_max
        encoding = {"input_features": (log_mel.clamp_min(maximum - 8) + 4) / 4,
                    "num_delay_tokens": self.num_delay_tokens}
        if is_first_audio_chunk:
            prompt = [self.bos_token_id] + [self.stream_pad_id] * (
                self.num_left_pad_tokens + self.num_delay_tokens
            )
            encoding["input_ids"] = torch.tensor([prompt] * len(clips), dtype=torch.long)
            encoding["attention_mask"] = torch.ones_like(encoding["input_ids"])
        return BatchFeature(encoding, tensor_type=return_tensors)

    def decode(self, token_ids, **kwargs):
        return self.tokenizer.decode(token_ids, **kwargs)

    def batch_decode(self, token_ids, **kwargs):
        return self.tokenizer.batch_decode(token_ids, **kwargs)
