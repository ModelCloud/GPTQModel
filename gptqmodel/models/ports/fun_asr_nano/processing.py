# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kaldi acoustic features and Tokenicer-backed Fun-ASR-Nano requests."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gptqmodel_torch.tokenization import Tokenicer

from ....utils.hub import cached_file
from ...processing import save_tokenizer
from ..native.auto import _hub_options
from ..runtime import BatchFeature, ProcessorMixin, SequenceFeatureExtractor, TokenizersBackend, safe_load_json_file
from ..runtime.audio_utils import hertz_to_mel, load_audio, make_list_of_audio_chat_template, window_function


def _audio_batch(audio):
    if isinstance(audio, (torch.Tensor, np.ndarray)) and audio.ndim == 2:
        return list(audio)
    return make_list_of_audio_chat_template(audio)


class FunAsrNanoFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_features", "input_features_mask"]

    def __init__(self, feature_size=80, sampling_rate=16000, frame_length=25, frame_shift=10,
                 num_frames_lfr=7, stride_lfr=6, window="hamming", padding_value=0.0,
                 return_attention_mask=True, **kwargs):
        super().__init__(
            feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value,
            return_attention_mask=return_attention_mask, **kwargs,
        )
        self.frame_length = frame_length
        self.frame_shift = frame_shift
        self.num_frames_lfr = num_frames_lfr
        self.stride_lfr = stride_lfr
        self.window = window
        self._frame_samples = int(sampling_rate * frame_length / 1000)
        self._hop_samples = int(sampling_rate * frame_shift / 1000)
        if self._frame_samples < 2 or min(self._hop_samples, num_frames_lfr, stride_lfr) < 1:
            raise ValueError("Fun-ASR-Nano requires positive acoustic frame sizes and strides")
        self._fft_length = 1 << (self._frame_samples - 1).bit_length()
        # Kaldi accumulates the windowed spectrum and mel energies in FP32.
        if window == "hamming":
            self._window = torch.hamming_window(self._frame_samples, periodic=False, dtype=torch.float32)
        else:
            self._window = torch.tensor(window_function(self._frame_samples, window, periodic=False), dtype=torch.float32)
        lower = hertz_to_mel(20, "kaldi")
        upper = hertz_to_mel(sampling_rate / 2, "kaldi")
        step = (upper - lower) / (feature_size + 1)
        edges = lower + torch.arange(feature_size + 2, dtype=torch.float32) * step
        fft_hertz = torch.arange(self._fft_length // 2, dtype=torch.float32) * (sampling_rate / self._fft_length)
        mel = 1127.0 * (1 + fft_hertz / 700).log()
        rising = (mel[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
        falling = (edges[2:] - mel[:, None]) / (edges[2:] - edges[1:-1])
        self._mel_filters = F.pad(torch.minimum(rising, falling).clamp_min(0).T.contiguous(), (0, 1)).T

    def to_dict(self):
        data = super().to_dict()
        for field in ("_frame_samples", "_hop_samples", "_fft_length", "_window", "_mel_filters"):
            data.pop(field, None)
        return data

    def _features(self, waveform):
        if isinstance(waveform, str):
            waveform = load_audio(waveform, sampling_rate=self.sampling_rate)
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.detach().to(device="cpu", dtype=torch.float32).numpy()
        signal = np.asarray(waveform, dtype=np.float32)
        if signal.ndim != 1 or signal.size < self._frame_samples:
            raise ValueError(f"Fun-ASR-Nano requires mono waveforms with at least {self._frame_samples} samples")
        frames = torch.from_numpy(signal.copy()).unfold(0, self._frame_samples, self._hop_samples)
        centered = frames - frames.mean(dim=-1, keepdim=True)
        previous = torch.cat((centered[:, :1], centered[:, :-1]), dim=-1)
        windowed = self._window * (centered - 0.97 * previous)
        spectrum = torch.fft.rfft(windowed, n=self._fft_length).abs().square()
        mel = (spectrum @ self._mel_filters).clamp_min(torch.finfo(torch.float32).eps).log()
        centers = torch.arange(0, len(mel), self.stride_lfr)
        offsets = torch.arange(self.num_frames_lfr) - (self.num_frames_lfr - 1) // 2
        indices = (centers[:, None] + offsets).clamp(0, len(mel) - 1)
        return mel[indices].flatten(start_dim=1).numpy()

    def __call__(self, audio, *, sampling_rate=None, return_tensors="pt", padding=True, max_length=None,
                 truncation=False, pad_to_multiple_of=None, return_attention_mask=None):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Fun-ASR-Nano expects a sampling rate of {self.sampling_rate} Hz")
        clips = _audio_batch(audio)
        if not clips:
            raise ValueError("Supply at least one Fun-ASR-Nano waveform")
        output = self.pad(
            {"input_features": [self._features(clip) for clip in clips]},
            padding=padding, max_length=max_length, truncation=truncation, pad_to_multiple_of=pad_to_multiple_of,
            return_attention_mask=return_attention_mask, return_tensors=return_tensors,
        )
        if "attention_mask" in output:
            output["input_features_mask"] = output.pop("attention_mask")
        return output


_LANGUAGE_NAMES = {
    "zh": "中文", "chinese": "中文", "中文": "中文",
    "en": "英文", "english": "英文", "英文": "英文",
    "ja": "日文", "japanese": "日文", "日文": "日文",
}


def _broadcast_text(value, size, name):
    rows = [value] * size if value is None or isinstance(value, str) else list(value)
    if len(rows) != size or any(row is not None and not isinstance(row, str) for row in rows):
        raise ValueError(f"Supply one {name} per audio clip")
    return rows


def _keyword_rows(keywords, size):
    if keywords is None or isinstance(keywords, str):
        return [[keywords] if keywords else []] * size
    if all(isinstance(item, str) for item in keywords):
        return [keywords] * size
    if len(keywords) != size or any(
        not isinstance(row, (tuple, list)) or any(not isinstance(keyword, str) for keyword in row) for row in keywords
    ):
        raise ValueError("Supply shared keywords or one keyword list per audio clip")
    return keywords


class FunAsrNanoProcessor(ProcessorMixin):
    model_input_names = ["input_ids", "attention_mask", *FunAsrNanoFeatureExtractor.model_input_names]

    def __init__(self, feature_extractor, tokenizer, audio_token="<|object_ref_start|>"):
        super().__init__(feature_extractor=feature_extractor, tokenizer=tokenizer,
                         chat_template=tokenizer.chat_template)
        self.audio_token = audio_token
        self.audio_token_id = tokenizer.convert_tokens_to_ids(audio_token)

    @classmethod
    def load(cls, src, *, config=None, tokenizer=None, auth=None, **kwargs):
        options = _hub_options(auth, kwargs)
        metadata = cached_file(src, "processor_config.json", **options)
        if metadata is None:
            raise OSError(f"No Fun-ASR-Nano processor metadata was found for {src!r}")
        settings = safe_load_json_file(metadata)
        if tokenizer is None:
            tokenizer = Tokenicer.load_provider(TokenizersBackend, src, **options)
        processor = cls(
            FunAsrNanoFeatureExtractor(**settings["feature_extractor"]), tokenizer,
            audio_token=settings.get("audio_token", "<|object_ref_start|>"),
        )
        if config is not None and processor.audio_token_id != config.audio_token_id:
            raise ValueError("Fun-ASR-Nano processor audio token does not match the model")
        return processor

    def save(self, dst, **kwargs):
        root = Path(dst)
        root.mkdir(parents=True, exist_ok=True)
        settings = {
            "audio_token": self.audio_token,
            "feature_extractor": self.feature_extractor.to_dict(),
            "processor_class": type(self).__name__,
        }
        (root / "processor_config.json").write_text(json.dumps(settings, indent=2) + "\n")
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def apply_transcription_request(self, audio, *, language=None, prompt=None, keywords=None, tokenize=True, **kwargs):
        clips = _audio_batch(audio)
        if not clips:
            raise ValueError("Supply at least one Fun-ASR-Nano waveform")
        languages = _broadcast_text(language, len(clips), "language")
        contexts = _broadcast_text(prompt, len(clips), "prompt")
        hotwords = _keyword_rows(keywords, len(clips))
        prompts = []
        for language_name, context, words in zip(languages, contexts, hotwords, strict=True):
            content = [{"type": "audio"}]
            if context is not None:
                content.append({"type": "text", "text": context})
            if words:
                content.append({"type": "keywords", "keywords": list(words)})
            if language_name is not None:
                name = _LANGUAGE_NAMES.get(language_name.strip().lower())
                if name is None:
                    raise ValueError(f"Unsupported Fun-ASR-Nano transcription language {language_name!r}")
                content.append({"type": "language", "language": name})
            prompts.append(self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
            ))
        return self(text=prompts, audio=clips, **kwargs) if tokenize else prompts

    def __call__(self, text, audio=None, *, padding=True, sampling_rate=None, return_tensors="pt",
                 output_labels=False, text_kwargs=None, audio_kwargs=None):
        if return_tensors != "pt":
            raise ValueError("Fun-ASR-Nano expects return_tensors='pt'")
        prompts = [text] if isinstance(text, str) else list(text)
        if not prompts:
            raise ValueError("Supply at least one Fun-ASR-Nano prompt")
        if audio is None:
            acoustic = {}
        else:
            clips = _audio_batch(audio)
            if len(clips) != len(prompts) or any(prompt.count(self.audio_token) != 1 for prompt in prompts):
                raise ValueError("Supply one waveform and one audio placeholder per Fun-ASR-Nano prompt")
            feature_options = {"sampling_rate": sampling_rate, "padding": padding} | (audio_kwargs or {})
            acoustic = self.feature_extractor(clips, **feature_options)
            if "input_features_mask" not in acoustic:
                raise ValueError("Fun-ASR-Nano requires an audio feature mask")
            prompts = [
                prompt.replace(self.audio_token, self.audio_token * length)
                for prompt, length in zip(prompts, acoustic["input_features_mask"].sum(-1).tolist(), strict=True)
            ]
        options = {"padding": padding, "padding_side": "left", "add_special_tokens": False} | (text_kwargs or {})
        encoded = self.tokenizer(prompts, **options, return_tensors="pt")
        batch = BatchFeature({**encoded, **acoustic}, tensor_type="pt")
        if output_labels:
            trainable = batch.attention_mask.bool() & batch.input_ids.ne(self.audio_token_id)
            batch["labels"] = batch.input_ids.masked_fill(~trainable, -100)
        return batch

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)
