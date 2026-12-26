# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cohere Transcribe 2 short-clip preprocessing using local checkpoint assets."""

import json
from pathlib import Path

import numpy as np
import torch

from ..native.parakeet.feature_extraction_parakeet import ParakeetFeatureExtractor
from ..runtime import TokenizersBackend


class CohereAsrV2Processor:
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        settings = config["feature_extractor"]
        self.feature_extractor = ParakeetFeatureExtractor(**{
            key: settings[key] for key in (
                "feature_size", "sampling_rate", "n_fft", "win_length", "hop_length", "preemphasis",
            )
        })

    @classmethod
    def from_pretrained(cls, directory, tokenizer=None, config=None, subfolder="", **kwargs):
        settings = json.loads((Path(directory) / subfolder / "processor_config.json").read_text())
        if tokenizer is None:
            tokenizer = TokenizersBackend.from_pretrained(directory, subfolder=subfolder, **kwargs)
        return cls(tokenizer, settings)

    def save_pretrained(self, directory, **kwargs):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        (root / "processor_config.json").write_text(json.dumps(self.config, indent=2) + "\n")
        return self.tokenizer.save_pretrained(directory, **kwargs)

    def decode(self, tokens, **kwargs):
        return self.tokenizer.decode(tokens, **kwargs)

    def prompt_ids(self, language=None, transcript_mode=None):
        values = {}
        for name, value in (("language", language), ("transcript_mode", transcript_mode)):
            slot = self.config["prompt_slots"][name]
            if value is None:
                value = slot.get("auto", slot["default"])
            elif value not in slot["values"]:
                raise ValueError(f"Unsupported {name} {value!r}")
            values[name] = value
        vocab = self.tokenizer.get_vocab()
        return [vocab[token.format(**values)] for token in self.config["prompt_template"]]

    def apply_transcription_request(self, audio, language=None, transcript_mode=None, *, sampling_rate=16000):
        """Build a batch from one mono waveform or a sequence of mono waveforms."""
        settings = self.config["feature_extractor"]
        if sampling_rate != settings["sampling_rate"]:
            raise ValueError(f"Expected {settings['sampling_rate']} Hz audio")
        prompt = self.prompt_ids(language, transcript_mode)
        if len(audio) == 0:
            raise ValueError("Empty audio")
        if np.isscalar(audio[0]) or getattr(audio[0], "ndim", None) == 0:
            audio = [audio]
        clips = []
        for clip in audio:
            samples = np.asarray(clip, dtype=np.float32)
            # Sample variance requires at least two valid frames.
            if samples.ndim != 1 or samples.size < 2 * settings["hop_length"]:
                raise ValueError("Expected mono audio with at least two frames")
            if samples.size > sampling_rate * settings["max_audio_clip_s"]:
                raise ValueError("Split long recordings into short clips before preprocessing")
            clips.append(samples)
        batch = self.feature_extractor(clips, sampling_rate=sampling_rate, return_tensors="pt")
        batch["decoder_input_ids"] = torch.tensor([prompt] * len(clips))
        return batch
