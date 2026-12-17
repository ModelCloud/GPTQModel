# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2023 The Kakao Enterprise Authors, the MMS-TTS Authors and the HuggingFace Inc. team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""VITS tokenizer backed by the package Python tokenizer runtime."""

import json
import logging
import os
from typing import Any

import pcre

from ._framework import PythonBackend


logger = logging.getLogger(__name__)

try:
    import phonemizer
except ImportError:
    phonemizer = None

try:
    import uroman as ur
except ImportError:
    ur = None


VOCAB_FILES_NAMES = {"vocab_file": "vocab.json"}
_NON_ROMAN_RE = pcre.compile(r"[^\x00-\x7F]")


def is_phonemizer_available():
    return phonemizer is not None


def is_uroman_available():
    return ur is not None


def has_non_roman_characters(input_string):
    return _NON_ROMAN_RE.search(input_string) is not None


class VitsTokenizer(PythonBackend):
    """Construct a VITS tokenizer. Also supports MMS-TTS."""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file,
        pad_token="<pad>",
        unk_token="<unk>",
        language=None,
        add_blank=True,
        normalize=True,
        phonemize=True,
        is_uroman=False,
        **kwargs,
    ) -> None:
        with open(vocab_file, encoding="utf-8") as vocab_handle:
            self.encoder = json.load(vocab_handle)

        self.decoder = {v: k for k, v in self.encoder.items()}
        self.language = language
        self.add_blank = add_blank
        self.normalize = normalize
        self.phonemize = phonemize

        self.is_uroman = is_uroman

        super().__init__(
            pad_token=pad_token,
            unk_token=unk_token,
            language=language,
            add_blank=add_blank,
            normalize=normalize,
            phonemize=phonemize,
            is_uroman=is_uroman,
            special_tokens_pattern="none",
            **kwargs,
        )

    @property
    def vocab_size(self):
        return len(self.encoder)

    def get_vocab(self):
        vocab = {
            self.convert_ids_to_tokens(i): i for i in range(self.vocab_size)
        }
        vocab.update(self.added_tokens_encoder)
        return vocab

    def normalize_text(self, input_string):
        all_vocabulary = list(self.encoder.keys()) + list(
            self.added_tokens_encoder.keys()
        )
        filtered_text = ""

        i = 0
        while i < len(input_string):
            found_match = False
            for word in all_vocabulary:
                if input_string[i : i + len(word)] == word:
                    filtered_text += word
                    i += len(word)
                    found_match = True
                    break

            if not found_match:
                filtered_text += input_string[i].lower()
                i += 1

        return filtered_text

    def _preprocess_char(self, text):
        if self.language == "ron":
            text = text.replace("ț", "ţ")
        return text

    def prepare_for_tokenization(
        self,
        text: str,
        is_split_into_words: bool = False,
        normalize: bool | None = None,
        **kwargs,
    ) -> tuple[str, dict[str, Any]]:
        normalize = normalize if normalize is not None else self.normalize

        if normalize:
            text = self.normalize_text(text)

        filtered_text = self._preprocess_char(text)

        if has_non_roman_characters(filtered_text) and self.is_uroman:
            if not is_uroman_available():
                logger.warning(
                    "Text to the tokenizer contains non-Roman characters. To apply the `uroman` pre-processing "
                    "step automatically, ensure the `uroman` Romanizer is installed with: `pip install uroman` "
                    "Note `uroman` requires python version >= 3.10"
                    "Otherwise, apply the Romanizer manually as per the instructions: https://github.com/isi-nlp/uroman"
                )
            else:
                uroman = ur.Uroman()
                filtered_text = uroman.romanize_string(filtered_text)

        if self.phonemize:
            if not is_phonemizer_available():
                raise ImportError(
                    "VitsTokenizer requires the `phonemizer` package to phonemize input text."
                )

            filtered_text = phonemizer.phonemize(
                filtered_text,
                language="en-us",
                backend="espeak",
                strip=True,
                preserve_punctuation=True,
                with_stress=True,
            )
            filtered_text = pcre.sub(r"\s+", " ", filtered_text)
        elif normalize:
            filtered_text = "".join(
                list(filter(lambda char: char in self.encoder, filtered_text))
            ).strip()

        return filtered_text, kwargs

    def _tokenize(self, text: str) -> list[str]:
        tokens = list(text)

        if self.add_blank:
            interspersed = [self._convert_id_to_token(0)] * (len(tokens) * 2 + 1)
            interspersed[1::2] = tokens
            tokens = interspersed

        return tokens

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        if self.add_blank and len(tokens) > 1:
            tokens = tokens[1::2]
        return "".join(tokens)

    def _convert_token_to_id(self, token):
        if token in self.encoder:
            return self.encoder[token]
        return self.unk_token_id

    def _convert_id_to_token(self, index):
        return self.decoder.get(index)

    def save_vocabulary(
        self, save_directory: str, filename_prefix: str | None = None
    ) -> tuple[str] | None:
        if not os.path.isdir(save_directory):
            return None

        vocab_file = os.path.join(
            save_directory,
            (filename_prefix + "-" if filename_prefix else "")
            + VOCAB_FILES_NAMES["vocab_file"],
        )

        with open(vocab_file, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    self.encoder, indent=2, sort_keys=True, ensure_ascii=False
                )
                + "\n"
            )

        return (vocab_file,)


__all__ = ["VitsTokenizer"]
