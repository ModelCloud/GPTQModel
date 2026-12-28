# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Canary's audio and language inputs using published processor assets."""

import numpy as np
import torch

from ..runtime import ProcessorMixin
from ..runtime.audio_utils import make_audio_chat_template_content, make_list_of_audio_chat_template


# Language codes select the prompts supported by the Canary 1B v2 release.
_LANGUAGES = {
    "bg": "Bulgarian", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "et": "Estonian", "fi": "Finnish", "fr": "French", "hr": "Croatian", "hu": "Hungarian",
    "it": "Italian", "lt": "Lithuanian", "lv": "Latvian", "mt": "Maltese", "nl": "Dutch", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sk": "Slovak", "sl": "Slovenian",
    "sv": "Swedish", "uk": "Ukrainian",
}
_LANGUAGE_CODES = {name.casefold(): code for code, name in _LANGUAGES.items()} | {code: code for code in _LANGUAGES}


def _language_codes(language, count):
    if isinstance(language, str):
        language = [language] * count
    if len(language) != count:
        raise ValueError("Supply one Canary language per waveform")
    try:
        return [_LANGUAGE_CODES[item.strip().casefold()] for item in language]
    except KeyError as error:
        raise ValueError(f"Canary does not support language {error.args[0]!r}") from error


class CanaryProcessor(ProcessorMixin):
    text_kwargs = {"padding": True, "return_tensors": "pt"}

    def __init__(self, feature_extractor, tokenizer, chat_template=None):
        super().__init__(feature_extractor=feature_extractor, tokenizer=tokenizer, chat_template=chat_template)
        self.audio_kwargs = {"sampling_rate": feature_extractor.sampling_rate, "return_tensors": "pt"}

    @property
    def model_input_names(self):
        return [*self.feature_extractor.model_input_names, "decoder_input_ids", "labels"]

    def __call__(self, audio=None, text=None, output_labels=False, **kwargs):
        if kwargs.get("return_tensors", "pt") != "pt":
            raise ValueError("Canary processor returns PyTorch tensors")
        inputs = super().__call__(audio=audio, text=text, **kwargs)
        if text is not None:
            tokens = inputs.pop("input_ids")
            inputs["decoder_input_ids"] = tokens[:, :-1] if output_labels else tokens
            if output_labels:
                labels = tokens[:, 1:]
                inputs["labels"] = labels.masked_fill(labels == self.tokenizer.pad_token_id, -100)
        return inputs

    def apply_chat_template(self, conversation, *, tokenize=False, return_dict=False, **kwargs):
        result = super().apply_chat_template(conversation, tokenize=tokenize, return_dict=tokenize, **kwargs)
        return result["decoder_input_ids"] if tokenize and not return_dict else result

    def apply_transcription_request(self, audio, source_language="en", target_language=None, punctuation=True,
                                    tokenize=True, **kwargs):
        samples = make_list_of_audio_chat_template(audio)
        if not samples:
            raise ValueError("Supply at least one audio waveform for Canary")
        sources = _language_codes(source_language, len(samples))
        targets = sources if target_language is None else _language_codes(target_language, len(samples))
        conversations = []
        for sample, source, target in zip(samples, sources, targets, strict=True):
            if tokenize and isinstance(sample, torch.Tensor):
                sample = sample.detach().to(device="cpu", dtype=torch.float32).numpy()
            if tokenize and isinstance(sample, (list, tuple)):
                sample = np.asarray(sample, dtype=np.float32)
            controls = {
                "type": "text", "source_language": source, "target_language": target, "punctuation": punctuation,
            }
            conversations.append([{"role": "user", "content": [make_audio_chat_template_content(sample), controls]}])
        return self.apply_chat_template(
            conversations, tokenize=tokenize, return_dict=True, add_generation_prompt=True, **kwargs,
        )
