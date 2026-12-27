# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite Speech log-mel features and audio placeholder expansion."""

import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from ..runtime import BatchFeature, ProcessorMixin
from ..runtime.audio_utils import load_audio, make_list_of_audio_chat_template, mel_filter_bank
from .configuration import GraniteSpeechConfig


class GraniteSpeechProcessor(ProcessorMixin):
    config_class = GraniteSpeechConfig

    def __init__(self, tokenizer, config, audio_token="<|audio|>", melspec_kwargs=None, chat_template=None):
        super().__init__(tokenizer=tokenizer, chat_template=chat_template)
        self.config = config
        self.audio_token = audio_token
        self.melspec_kwargs = {
            "sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160,
            "n_mels": config.audio_config.input_dim // 2, **(melspec_kwargs or {}),
        }
        self.sampling_rate = self.melspec_kwargs["sample_rate"]
        self.n_fft = self.melspec_kwargs["n_fft"]
        self.hop_length = self.melspec_kwargs["hop_length"]
        self.window = torch.hann_window(self.melspec_kwargs["win_length"], dtype=torch.float32)
        self.mel_filters = torch.as_tensor(mel_filter_bank(
            self.n_fft // 2 + 1, self.melspec_kwargs["n_mels"], 0.0, self.sampling_rate / 2, self.sampling_rate,
        ), dtype=torch.float32)

    @classmethod
    def load(cls, model_id_or_path, tokenizer=None, config=None, subfolder="", **kwargs):
        from ....utils.hf import load_hf_tokenizer

        root = Path(model_id_or_path) / subfolder
        if config is None:
            config = cls.config_class.load(model_id_or_path, subfolder=subfolder, **kwargs)
        if tokenizer is None:
            tokenizer = load_hf_tokenizer(model_id_or_path, model_config=config, subfolder=subfolder, **kwargs)
        path = root / "processor_config.json"
        settings = json.loads(path.read_text()) if path.exists() else {}
        path = root / "preprocessor_config.json"
        frontend = settings.get("feature_extractor", json.loads(path.read_text()) if path.exists() else {})
        path = root / "chat_template.jinja"
        template = path.read_text() if path.exists() else tokenizer.chat_template
        return cls(tokenizer, config, settings.get("audio_token", "<|audio|>"), frontend.get("melspec_kwargs"), template)

    def save(self, directory, **kwargs):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        settings = {"processor_class": type(self).__name__, "audio_token": self.audio_token,
                    "feature_extractor": {"melspec_kwargs": self.melspec_kwargs}}
        (root / "processor_config.json").write_text(json.dumps(settings, indent=2) + "\n")
        if self.chat_template is not None:
            (root / "chat_template.jinja").write_text(self.chat_template)
        return self.tokenizer.save(directory, **kwargs)

    def _features(self, clips):
        waveforms = []
        for clip in clips:
            if isinstance(clip, str):
                clip = load_audio(clip, sampling_rate=self.sampling_rate)
            waveform = torch.as_tensor(clip, dtype=torch.float32, device="cpu")
            if waveform.ndim == 2 and waveform.shape[0] == 1:
                waveform = waveform.squeeze(0)
            if waveform.ndim != 1 or waveform.numel() <= self.n_fft // 2:
                raise ValueError("Granite Speech requires a mono waveform longer than half the FFT window")
            waveforms.append(waveform)

        padded = pad_sequence(waveforms, batch_first=True)
        stft = torch.stft(padded, self.n_fft, hop_length=self.hop_length, win_length=self.window.numel(),
                          window=self.window, return_complex=True)
        mel = (stft.abs().square().transpose(1, 2) @ self.mel_filters).clamp_min(1e-10).log10()
        mel = (torch.maximum(mel, mel.amax(dim=(1, 2), keepdim=True) - 8) + 4) / 4
        features = mel[:, :mel.size(1) // 2 * 2].reshape(len(clips), -1, 2 * mel.size(-1))
        window = self.config.window_size
        queries = window // self.config.downsample_rate

        def projected_length(frames):
            return (frames + window - 1) // window * queries

        counts = [projected_length((clip.numel() // self.hop_length + 1) // 2) for clip in waveforms]
        mask = torch.arange(projected_length(features.shape[1])) < torch.tensor(counts)[:, None]
        return features, mask, counts

    def __call__(self, text, audio=None, sampling_rate=None, images=None, videos=None, return_tensors="pt", **kwargs):
        if images is not None or videos is not None:
            raise ValueError("Granite Speech accepts audio and text")
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Granite Speech requires {self.sampling_rate} Hz audio")
        prompts = [text] if isinstance(text, str) else list(text)
        clips = make_list_of_audio_chat_template(audio) if audio is not None else []
        if sum(prompt.count(self.audio_token) for prompt in prompts) != len(clips):
            raise ValueError("Each Granite Speech audio clip requires one placeholder in the prompt")
        extra = {}
        if clips:
            features, mask, counts = self._features(clips)
            lengths = iter(counts)
            expanded = []
            for prompt in prompts:
                head, *tails = prompt.split(self.audio_token)
                expanded.append(head + "".join(self.audio_token * next(lengths) + tail for tail in tails))
            prompts = expanded
            extra.update(input_features=features, input_features_mask=mask)
        options = self._merge_kwargs(self.valid_processor_kwargs, **kwargs)["text_kwargs"]
        return BatchFeature(dict(self.tokenizer(prompts, return_tensors=return_tensors, **options), **extra),
                            tensor_type=return_tensors)
