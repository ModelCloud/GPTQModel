# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Waveform normalization and Tokenicer transcription prompts."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ....utils.hub import cached_file
from ...processing import save_tokenizer
from ..native.auto import NativeTokenizer, _hub_options
from ..runtime import BatchFeature, ProcessorMixin, safe_load_json_file
from ..runtime.audio_utils import load_audio
from .configuration import VibeVoiceAsrConfig


class VibeVoiceAsrProcessor(ProcessorMixin):
    model_input_names = ["input_ids", "attention_mask", "input_values", "padding_mask"]

    def __init__(self, tokenizer, settings, hop_length=3200):
        self.tokenizer = tokenizer
        self.settings = settings
        config = settings["feature_extractor"]
        self.sampling_rate = config.get("sampling_rate", 24000)
        self.gain = 10 ** (config.get("target_dB_FS", -25) / 20)
        self.normalize_audio = config.get("normalize_audio", True)
        self.eps = config.get("eps", 1e-6)
        self.hop_length = hop_length
        self.audio_token = settings.get("audio_token", "<|box_start|>")
        self.audio_bos_token = settings.get("audio_bos_token", "<|object_ref_start|>")
        self.audio_eos_token = settings.get("audio_eos_token", "<|object_ref_end|>")
        self.duration_token = settings.get("audio_duration_token", "<|AUDIO_DURATION|>")

    @classmethod
    def load(cls, src, *, tokenizer=None, config=None, auth=None, subfolder="", **kwargs):
        selection = _hub_options(auth, {"subfolder": subfolder, **kwargs})
        path = cached_file(src, "processor_config.json", **selection)
        if tokenizer is None:
            tokenizer = NativeTokenizer.load(src, subfolder=subfolder, auth=auth, **kwargs)
        if config is None:
            config = VibeVoiceAsrConfig.load(src, subfolder=subfolder, auth=auth, **kwargs)
        return cls(tokenizer, safe_load_json_file(path), config.acoustic_tokenizer_encoder_config.hop_length)

    def save(self, dst, **kwargs):
        root = Path(dst)
        root.mkdir(parents=True, exist_ok=True)
        (root / "processor_config.json").write_text(json.dumps(self.settings, indent=2) + "\n")
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    @staticmethod
    def _batch(audio):
        if isinstance(audio, (str, Path)):
            return [audio]
        if audio is None or not len(audio):
            raise ValueError("Supply a nonempty VibeVoice ASR waveform or batch")
        first = audio[0]
        if not isinstance(first, str) and (np.isscalar(first) or isinstance(first, torch.Tensor) and first.ndim == 0):
            return [audio]
        return list(audio)

    def __call__(self, text, audio=None, *, sampling_rate=None, return_tensors="pt", output_labels=False):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Expected {self.sampling_rate} Hz VibeVoice ASR waveforms")
        if return_tensors != "pt":
            raise ValueError("VibeVoice ASR returns PyTorch tensors")
        prompts = [text] if isinstance(text, str) else list(text)
        features = {}
        if audio is not None:
            clips = []
            waves = self._batch(audio)
            if len(waves) != len(prompts):
                raise ValueError("Supply one VibeVoice ASR prompt per waveform")
            for index, (wave, prompt) in enumerate(zip(waves, prompts, strict=True)):
                if isinstance(wave, (str, Path)):
                    wave = load_audio(str(wave), sampling_rate=self.sampling_rate)
                clip = torch.as_tensor(wave, dtype=torch.float32, device="cpu")
                if clip.ndim != 1 or clip.numel() == 0:
                    raise ValueError("VibeVoice ASR expects nonempty mono waveforms")
                if not torch.isfinite(clip).all():
                    raise ValueError("VibeVoice ASR waveform samples must be finite")
                if self.normalize_audio:
                    clip = clip * (self.gain / (clip.square().mean().sqrt() + self.eps))
                    if clip.abs().max() > 1:
                        clip = clip / (clip.abs().max() + self.eps)
                slots = (clip.numel() + self.hop_length - 1) // self.hop_length
                if prompt.count(self.audio_token) != 1:
                    raise ValueError("VibeVoice ASR requires one audio placeholder per prompt")
                duration = f"{clip.numel() / self.sampling_rate:.2f}"
                prompts[index] = prompt.replace(self.duration_token, duration).replace(self.audio_token, self.audio_token * slots)
                clips.append(clip)
            lengths = torch.tensor([clip.numel() for clip in clips])
            values = pad_sequence(clips, batch_first=True)
            values = F.pad(values, (0, -values.shape[-1] % self.hop_length))
            features = {
                "input_values": values[:, None, :],
                "padding_mask": (torch.arange(values.shape[-1]) < lengths[:, None]).int(),
            }
        tokens = self.tokenizer(prompts, padding=True, padding_side="left", add_special_tokens=False, return_tensors="pt")
        result = {"input_ids": tokens.input_ids, "attention_mask": tokens.attention_mask, **features}
        if output_labels:
            ignored = ~tokens.attention_mask.bool()
            for marker in (self.audio_token, self.audio_bos_token, self.audio_eos_token):
                ignored = ignored | tokens.input_ids.eq(self.tokenizer.convert_tokens_to_ids(marker))
            result["labels"] = tokens.input_ids.masked_fill(ignored, -100)
        return BatchFeature(data=result, tensor_type="pt")

    def apply_transcription_request(self, audio, prompt=None, *, tokenize=True, system_prompt=None, **kwargs):
        waves = self._batch(audio)
        context = [prompt] * len(waves) if prompt is None or isinstance(prompt, str) else list(prompt)
        if len(context) != len(waves):
            raise ValueError("Supply one VibeVoice ASR context string per waveform")
        texts = []
        options = {} if system_prompt is None else {"system_prompt": system_prompt}
        for extra in context:
            content = [{"type": "audio"}]
            if extra is not None:
                content.append({"type": "text", "text": extra})
            texts.append(self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
                audio_token=self.audio_token, **options,
            ))
        return self(texts, waves, **kwargs) if tokenize else texts

    @staticmethod
    def _segments(decoded):
        text = decoded.strip().removeprefix("assistant\n").lstrip()
        if not text.startswith("["):
            return text
        try:
            segments = json.loads(text)
        except json.JSONDecodeError:
            # Preserve complete segments if a token limit interrupted the transcript.
            decoder = json.JSONDecoder()
            remainder, segments = text[1:].lstrip(), []
            while remainder:
                try:
                    segment, end = decoder.raw_decode(remainder)
                except json.JSONDecodeError:
                    break
                segments.append(segment)
                remainder = remainder[end:].lstrip().removeprefix(",").lstrip()
            if not segments:
                return text
        for segment in segments:
            if not isinstance(segment, dict) or not isinstance(segment.get("Content"), str):
                return text
            for field in ("Start", "End"):
                if field in segment:
                    if not isinstance(segment[field], (int, float)):
                        return text
                    segment[field] = float(segment[field])
        return segments

    @classmethod
    def _format_output(cls, decoded, return_format):
        if return_format == "raw":
            return decoded
        segments = cls._segments(decoded)
        if return_format == "parsed" or isinstance(segments, str):
            return segments
        return " ".join(segment["Content"] for segment in segments).strip()

    def decode(self, token_ids, *, return_format="raw", **kwargs):
        if return_format not in ("raw", "parsed", "transcription_only"):
            raise ValueError(f"Unknown VibeVoice ASR return format {return_format!r}")
        if return_format != "raw":
            kwargs["skip_special_tokens"] = True
        if isinstance(token_ids, (torch.Tensor, np.ndarray)):
            token_ids = token_ids.tolist()
        if len(token_ids) and isinstance(token_ids[0], (list, tuple)):
            return [self._format_output(text, return_format) for text in self.tokenizer.batch_decode(token_ids, **kwargs)]
        return self._format_output(self.tokenizer.decode(token_ids, **kwargs), return_format)

    def batch_decode(self, token_ids, **kwargs):
        return self.decode(token_ids, **kwargs)
