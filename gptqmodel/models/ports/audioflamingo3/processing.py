# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Audio Flamingo 3 waveform framing and Tokenicer-backed prompts."""

import numpy as np
import torch

from ..native.whisper.feature_extraction_whisper import WhisperFeatureExtractor
from ..runtime import ProcessorMixin
from ..runtime.audio_utils import make_audio_chat_template_content, make_list_of_audio_chat_template
from .modeling import audio_token_lengths


def _audio_array(clip):
    if isinstance(clip, torch.Tensor):
        return clip.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(clip, dtype=np.float32)


class AudioFlamingo3Processor(ProcessorMixin):
    audio_kwargs = {"sampling_rate": 16000}
    model_input_names = ["input_ids", "attention_mask", "input_features", "input_features_mask"]

    def __init__(
        self, feature_extractor: WhisperFeatureExtractor, tokenizer, chat_template=None,
        audio_token="<sound>", default_transcription_prompt="Transcribe the input speech.", max_audio_len=600,
    ):
        super().__init__(feature_extractor, tokenizer, chat_template=chat_template or tokenizer.chat_template)
        self.audio_token = audio_token
        self.audio_token_id = tokenizer.convert_tokens_to_ids(audio_token)
        self.default_transcription_prompt = default_transcription_prompt
        self.max_audio_len = max_audio_len
        if self.audio_token_id is None or self.audio_token_id == tokenizer.unk_token_id:
            raise ValueError("The Audio Flamingo 3 tokenizer requires its audio marker")
        if max_audio_len < feature_extractor.chunk_length:
            raise ValueError("Audio Flamingo 3 needs at least one audio window")

    def __call__(self, text, audio=None, *, output_labels=False, return_tensors="pt", **kwargs):
        if return_tensors != "pt":
            raise ValueError("Audio Flamingo 3 produces PyTorch tensors")
        text_options = kwargs.get("text_kwargs", {})
        if not any("padding_side" in group for group in (kwargs, text_options, kwargs.get("common_kwargs", {}))):
            kwargs["text_kwargs"] = {**text_options, "padding_side": "left"}
        batch = super().__call__(text=text, audio=audio, return_tensors="pt", **kwargs)
        if output_labels:
            labels = batch.input_ids.clone()
            labels.masked_fill_(~batch.attention_mask.bool(), -100)
            for token_id in self.audio_token_ids:
                labels.masked_fill_(labels.eq(token_id), -100)
            batch["labels"] = labels
        return batch

    def validate_inputs(self, text=None, audio=None, **kwargs):
        super().validate_inputs(text=text, audio=audio, **kwargs)
        if audio is not None and (text is None or len(text) != len(audio) or any(
            prompt.count(self.audio_token) != 1 for prompt in text
        )):
            raise ValueError("Audio Flamingo 3 requires one audio marker and one recording per prompt")

    def _process_audio(self, audio, sampling_rate=16000, **kwargs):
        extractor = self.feature_extractor
        if sampling_rate != extractor.sampling_rate:
            raise ValueError(f"Audio Flamingo 3 expects {extractor.sampling_rate} Hz audio")
        window_size = extractor.n_samples
        stop_at = (self.max_audio_len // extractor.chunk_length) * window_size
        windows = []
        window_counts = []
        for raw_clip in audio:
            clip = _audio_array(raw_clip)
            if clip.ndim != 1 or not len(clip):
                raise ValueError("Supply nonempty mono recordings to Audio Flamingo 3")
            windows_for_clip = [
                clip[start:start + window_size] for start in range(0, min(len(clip), stop_at), window_size)
            ]
            windows.extend(windows_for_clip)
            window_counts.append(len(windows_for_clip))

        kwargs.update(padding="max_length", max_length=window_size, return_attention_mask=True, return_tensors="pt")
        batch = extractor(windows, sampling_rate=sampling_rate, **kwargs)
        mask = batch.pop("attention_mask")
        lengths = audio_token_lengths(mask.sum(-1))
        per_clip = [int(chunk.sum()) for chunk in lengths.split(window_counts)]
        if min(per_clip) < 1:
            raise ValueError("The recording is too short to produce an Audio Flamingo 3 token")
        batch["input_features_mask"] = mask
        return batch, [self._expand_audio_placeholder(length) for length in per_clip]

    def _expand_audio_placeholder(self, length):
        return self.audio_token * length

    def apply_chat_template(
        self, conversation, chat_template=None, *, tokenize=False, return_dict=False,
        return_tensors="pt", processor_kwargs=None, add_generation_prompt=False, **kwargs,
    ):
        if not conversation:
            raise ValueError("Supply a nonempty Audio Flamingo 3 conversation")
        conversations, batched = self._normalize_conversations(conversation)
        template = self._resolve_chat_template(chat_template)
        text = self.tokenizer.apply_chat_template(
            conversations if batched else conversations[0], chat_template=template,
            tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs,
        )
        if not tokenize:
            return text
        options = dict(processor_kwargs or {})
        for key in ("padding", "sampling_rate", "text_kwargs", "audio_kwargs", "output_labels"):
            if key in kwargs:
                options[key] = kwargs[key]
        _, _, audio, _ = self._multimodal_inputs_from_conversations(
            conversations, self._resolve_audio_loading_params(options), False,
        )
        batch = self(text=text, audio=audio or None, return_tensors=return_tensors, **options)
        return batch if return_dict else batch.input_ids

    def apply_transcription_request(self, audio, prompt=None, *, tokenize=True, **kwargs):
        recordings = [
            clip if isinstance(clip, str) else _audio_array(clip)
            for clip in make_list_of_audio_chat_template(audio)
        ]
        if not recordings:
            raise ValueError("Supply at least one Audio Flamingo 3 recording")
        prompts = [prompt] * len(recordings) if prompt is None or isinstance(prompt, str) else list(prompt)
        if len(prompts) != len(recordings) or any(value is not None and not isinstance(value, str) for value in prompts):
            raise ValueError("Supply one transcription prompt per Audio Flamingo 3 recording")
        conversations = [[{
            "role": "user",
            "content": [
                {"type": "text", "text": self.default_transcription_prompt if text is None else text},
                make_audio_chat_template_content(clip),
            ],
        }] for clip, text in zip(recordings, prompts, strict=True)]
        kwargs.setdefault("padding", True)
        return self.apply_chat_template(
            conversations, tokenize=tokenize, add_generation_prompt=True, return_dict=True, **kwargs,
        )
