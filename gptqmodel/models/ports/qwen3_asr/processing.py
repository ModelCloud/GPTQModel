# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 ASR audio features and transcription prompts."""

import json
from pathlib import Path

import numpy as np
import torch

from gptqmodel_torch.log_mel_encoder import spatial_audio_token_count

from ..native.whisper.feature_extraction_whisper import WhisperFeatureExtractor
from ..runtime import BatchFeature, TokenizersBackend


class Qwen3ASRProcessor:
    def __init__(self, tokenizer, settings):
        self.tokenizer = tokenizer
        self.settings = settings
        config = settings.get("feature_extractor", settings)
        self.sampling_rate = config.get("sampling_rate", 16000)
        self.min_samples = config.get("min_length", 8000)
        self.chunk_frames = config.get("n_window", 50) * 2
        self.hop_length = config.get("hop_length", 160)
        self.feature_extractor = WhisperFeatureExtractor(
            feature_size=config.get("feature_size", 128), sampling_rate=self.sampling_rate,
            n_fft=config.get("n_fft", 400), hop_length=self.hop_length, dither=config.get("dither", 0.0),
        )

    @classmethod
    def from_pretrained(cls, directory, tokenizer=None, config=None, subfolder="", **kwargs):
        root = Path(directory) / subfolder
        path = root / "processor_config.json"
        if not path.exists():
            path = root / "preprocessor_config.json"
        if tokenizer is None:
            tokenizer = TokenizersBackend.from_pretrained(directory, subfolder=subfolder, **kwargs)
        return cls(tokenizer, json.loads(path.read_text()))

    def save_pretrained(self, directory, **kwargs):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / "processor_config.json").write_text(json.dumps(self.settings, indent=2) + "\n")
        return self.tokenizer.save_pretrained(directory, **kwargs)

    def apply_transcription_request(self, audio, *, language=None, sampling_rate=16000, return_tensors="pt"):
        if sampling_rate != self.sampling_rate:
            raise ValueError(f"Expected {self.sampling_rate} Hz audio")
        if not len(audio):
            raise ValueError("Expected a nonempty clip or batch")
        if np.isscalar(audio[0]) or getattr(audio[0], "ndim", None) == 0:
            audio = [audio]
        clips = []
        for waveform in audio:
            x = np.asarray(waveform, dtype=np.float32)
            if x.ndim != 1 or not x.size:
                raise ValueError("Expected nonempty mono waveforms")
            clips.append(np.pad(x, (0, max(0, self.min_samples - x.size))))
        lengths = torch.tensor([len(x) // self.hop_length for x in clips])
        features = self.feature_extractor(
            clips, sampling_rate=sampling_rate, padding="longest", truncation=False,
            pad_to_multiple_of=self.chunk_frames * self.hop_length, return_attention_mask=False, return_tensors="pt",
        ).input_features
        valid = torch.arange(features.shape[-1])[None] < lengths[:, None]
        features = features.masked_fill(~valid[:, None], 0)
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio"}]}], tokenize=False, add_generation_prompt=True
        )
        prompts = []
        for length in lengths.tolist():
            slots = spatial_audio_token_count(length, self.chunk_frames)
            text = prompt.replace("<|audio_pad|>", "<|audio_pad|>" * slots)
            if language is not None:
                text += f"language {language}<asr_text>"
            prompts.append(text)
        out = self.tokenizer(prompts, add_special_tokens=False, padding=True, padding_side="left", return_tensors="pt")
        return BatchFeature(
            {"input_ids": out.input_ids, "attention_mask": out.attention_mask,
             "input_features": features, "input_features_mask": valid.long()}, tensor_type=return_tensors,
        )

    def decode(self, tokens, *, return_format="raw", **kwargs):
        decoded = self.tokenizer.batch_decode(tokens, skip_special_tokens=True, **kwargs)
        if return_format == "raw":
            return decoded
        parsed = []
        for text in decoded:
            prefix, separator, content = text.partition("<asr_text>")
            language = prefix.strip().removeprefix("language ") if separator else ""
            parsed.append({"language": language, "transcription": (content if separator else text).strip()})
        if return_format == "parsed":
            return parsed
        if return_format == "transcription_only":
            return [row["transcription"] for row in parsed]
        raise ValueError(f"Unknown transcription return_format {return_format!r}")
