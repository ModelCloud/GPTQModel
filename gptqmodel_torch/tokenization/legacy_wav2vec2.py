# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2021 The Facebook Inc. and The HuggingFace Inc. team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Wav2Vec2 CTC and phoneme tokenizers backed by the package Python backend."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, Any, Union

import numpy as np
from tokenicer.legacy_ctc import Wav2Vec2CTCTokenizerMixin
from tokenizers import AddedToken

from ..runtime.generic import to_py_obj
from ..runtime.model_output import ModelOutput

from ._framework import PythonBackend


logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    import torch


VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.json",
    "tokenizer_config_file": "tokenizer_config.json",
}

ListOfDict = list[dict[str, int | str]]


@dataclass
class Wav2Vec2CTCTokenizerOutput(ModelOutput):
    """Output type of :class:`Wav2Vec2CTCTokenizer`, with transcription."""

    text: list[str] | str
    char_offsets: list[ListOfDict] | ListOfDict = None
    word_offsets: list[ListOfDict] | ListOfDict = None


@dataclass
class Wav2Vec2PhonemeCTCTokenizerOutput(ModelOutput):
    """Output type of :class:`Wav2Vec2PhonemeCTCTokenizer`, with transcription."""

    text: list[str] | str
    char_offsets: list[ListOfDict] | ListOfDict = None


def _is_phonemizer_available() -> bool:
    try:
        return importlib.util.find_spec("phonemizer") is not None
    except (ImportError, ValueError):
        return False


def _require_phonemizer(name: str) -> None:
    if _is_phonemizer_available():
        return
    raise ImportError(
        f"\n{name} requires the phonemizer library but it was not found in your environment. "
        "You can install it with pip:\n"
        "`pip install phonemizer`. phonemizer also needs the `espeak-ng` system library, "
        "which pip cannot install (e.g.\n"
        "`apt install espeak-ng` on Debian/Ubuntu, `brew install espeak-ng` on macOS).\n"
    )


class Wav2Vec2CTCTokenizer(Wav2Vec2CTCTokenizerMixin, PythonBackend):
    """Bind Tokenicer's Wav2Vec2 CTC vocabulary to the package tokenizer backend."""

    _added_token_type = AddedToken
    _ctc_output_type = Wav2Vec2CTCTokenizerOutput


class Wav2Vec2PhonemeCTCTokenizer(PythonBackend):
    """Constructs a Wav2Vec2PhonemeCTC tokenizer."""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        phone_delimiter_token=" ",
        word_delimiter_token=None,
        do_phonemize=True,
        phonemizer_lang="en-us",
        phonemizer_backend="espeak",
        **kwargs,
    ):
        # Recover delimiters from V5 ``*_token`` auto-promotion; they aren't
        # vocab tokens.
        model_specific = kwargs.get("model_specific_special_tokens") or {}
        if "word_delimiter_token" in model_specific:
            word_delimiter_token = model_specific.pop("word_delimiter_token")
        if "phone_delimiter_token" in model_specific:
            phone_delimiter_token = model_specific.pop("phone_delimiter_token")
        if not model_specific:
            kwargs.pop("model_specific_special_tokens", None)

        self._word_delimiter_token = word_delimiter_token
        self._phone_delimiter_token = phone_delimiter_token
        self.do_phonemize = do_phonemize
        self.phonemizer_lang = phonemizer_lang
        self.phonemizer_backend = phonemizer_backend
        # Created on first use so loading and decoding work without phonemizer.
        self._phonemizer_backend = None

        with open(vocab_file, encoding="utf-8") as vocab_handle:
            self.encoder = json.load(vocab_handle)
        self.decoder = {v: k for k, v in self.encoder.items()}

        super().__init__(
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            do_phonemize=do_phonemize,
            phonemizer_lang=phonemizer_lang,
            phonemizer_backend=phonemizer_backend,
            **kwargs,
        )
        self.init_kwargs["word_delimiter_token"] = word_delimiter_token
        self.init_kwargs["phone_delimiter_token"] = phone_delimiter_token

    @property
    def vocab_size(self) -> int:
        return len(self.decoder)

    def get_vocab(self) -> dict:
        vocab = dict(self.encoder.copy())
        vocab.update(self.added_tokens_encoder)
        return vocab

    def _add_tokens(
        self, new_tokens: list[str] | list[AddedToken], special_tokens: bool = False
    ) -> int:
        # Overwritten to never strip!
        to_add = []
        for token in new_tokens:
            if isinstance(token, str):
                to_add.append(
                    AddedToken(
                        token,
                        rstrip=False,
                        lstrip=False,
                        normalized=True,
                        special=special_tokens,
                    )
                )
            else:
                to_add.append(token)

        return super()._add_tokens(to_add, special_tokens)

    def init_backend(self, phonemizer_lang: str):
        """Initialize the phonemizer backend for ``phonemizer_lang``."""
        _require_phonemizer(self.__class__.__name__)
        from phonemizer.backend import BACKENDS

        self._phonemizer_backend = BACKENDS[self.phonemizer_backend](
            phonemizer_lang, language_switch="remove-flags"
        )

    def prepare_for_tokenization(
        self,
        text: str,
        is_split_into_words: bool = False,
        phonemizer_lang: str | None = None,
        do_phonemize: bool | None = None,
        **kwargs,
    ) -> tuple[str, dict[str, Any]]:
        if is_split_into_words:
            text = " " + text

        if do_phonemize is not None:
            self.do_phonemize = do_phonemize

        if phonemizer_lang is not None:
            self.phonemizer_lang = phonemizer_lang
            self._phonemizer_backend = None

        return (text, {})

    def _tokenize(self, text, **kwargs):
        # Make sure whitespace is stripped to prevent <unk>.
        text = text.strip()

        if self.do_phonemize:
            text = text.lower()
            text = self.phonemize(text, self.phonemizer_lang)

        # Make sure ' ' is between phonemes.
        tokens = text.split(" ")

        tokens = list(filter(lambda p: p.strip() != "", tokens))
        return tokens

    def phonemize(
        self, text: str, phonemizer_lang: str | None = None
    ) -> str:
        if phonemizer_lang is not None and phonemizer_lang != self.phonemizer_lang:
            self.init_backend(phonemizer_lang)
        elif self._phonemizer_backend is None:
            self.init_backend(self.phonemizer_lang)

        from phonemizer.separator import Separator

        word_delimiter = (
            self.word_delimiter_token + " "
            if self.word_delimiter_token is not None
            else ""
        )

        separator = Separator(
            phone=self.phone_delimiter_token, word=word_delimiter, syllable=""
        )
        phonemes = self._phonemizer_backend.phonemize(
            [text],
            separator=separator,
        )
        phonemes = phonemes[0].strip()

        return phonemes

    @property
    def word_delimiter_token(self) -> str:
        if self._word_delimiter_token is None:
            if self.verbose:
                logger.error("Using word_delimiter_token, but it is not set yet.")
            return None
        return str(self._word_delimiter_token)

    @property
    def word_delimiter_token_id(self) -> int | None:
        if self._word_delimiter_token is None:
            return None
        return self.convert_tokens_to_ids(self.word_delimiter_token)

    @word_delimiter_token.setter
    def word_delimiter_token(self, value):
        self._word_delimiter_token = value

    @word_delimiter_token_id.setter
    def word_delimiter_token_id(self, value):
        self._word_delimiter_token = self.convert_tokens_to_ids(value)

    @property
    def phone_delimiter_token(self) -> str:
        if self._phone_delimiter_token is None:
            if self.verbose:
                logger.error("Using phone_delimiter_token, but it is not set yet.")
            return None
        return str(self._phone_delimiter_token)

    @property
    def phone_delimiter_token_id(self) -> int | None:
        if self._phone_delimiter_token is None:
            return None
        return self.convert_tokens_to_ids(self.phone_delimiter_token)

    @phone_delimiter_token.setter
    def phone_delimiter_token(self, value):
        self._phone_delimiter_token = value

    @phone_delimiter_token_id.setter
    def phone_delimiter_token_id(self, value):
        self._phone_delimiter_token = self.convert_tokens_to_ids(value)

    def _convert_token_to_id(self, token: str) -> int:
        return self.encoder.get(token, self.encoder.get(self.unk_token))

    def _convert_id_to_token(self, index: int) -> str:
        result = self.decoder.get(index, self.unk_token)
        return result

    def convert_tokens_to_string(
        self,
        tokens: list[str],
        group_tokens: bool = True,
        spaces_between_special_tokens: bool = False,
        filter_word_delimiter_token: bool = True,
        output_char_offsets: bool = False,
    ) -> str:
        if group_tokens:
            chars, char_repetitions = zip(
                *(
                    (token, len(list(group_iter)))
                    for token, group_iter in groupby(tokens)
                )
            )
        else:
            chars = tokens
            char_repetitions = len(tokens) * [1]

        processed_chars = list(
            filter(lambda char: char != self.pad_token, chars)
        )

        if filter_word_delimiter_token and self.word_delimiter_token is not None:
            processed_chars = list(
                filter(
                    lambda token: token != self.word_delimiter_token,
                    processed_chars,
                )
            )

        char_offsets = None
        if output_char_offsets:
            word_delimiter_token_for_offsets = (
                self.word_delimiter_token
                if filter_word_delimiter_token is True
                else None
            )
            char_offsets = self._compute_offsets(
                char_repetitions,
                chars,
                self.pad_token,
                word_delimiter_token=word_delimiter_token_for_offsets,
            )

            if len(char_offsets) != len(processed_chars):
                raise ValueError(
                    f"`char_offsets`: {char_offsets} and `processed_tokens`: {processed_chars}"
                    " have to be of the same length, but are: `len(offsets)`: "
                    f"{len(char_offsets)} and `len(processed_tokens)`: {len(processed_chars)}"
                )

            for i, char in enumerate(processed_chars):
                char_offsets[i]["char"] = char

        string = " ".join(processed_chars).strip()

        return {"text": string, "char_offsets": char_offsets}

    @staticmethod
    def _compute_offsets(
        char_repetitions: list[int],
        chars: list[str],
        ctc_token: int,
        word_delimiter_token: int | None = None,
    ) -> list[dict[str, str | int]]:
        end_indices = np.asarray(char_repetitions).cumsum()
        start_indices = np.concatenate(([0], end_indices[:-1]))

        offsets = [
            {"char": t, "start_offset": s, "end_offset": e}
            for t, s, e in zip(chars, start_indices, end_indices)
        ]

        offsets = list(
            filter(lambda offsets: offsets["char"] != ctc_token, offsets)
        )

        if word_delimiter_token is not None:
            offsets = list(
                filter(
                    lambda offsets: offsets["char"] != word_delimiter_token,
                    offsets,
                )
            )

        return offsets

    def _decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        group_tokens: bool = True,
        filter_word_delimiter_token: bool = True,
        spaces_between_special_tokens: bool = False,
        output_char_offsets: bool = False,
    ) -> str:
        filtered_tokens = self.convert_ids_to_tokens(
            token_ids, skip_special_tokens=skip_special_tokens
        )

        string_output = self.convert_tokens_to_string(
            filtered_tokens,
            group_tokens=group_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
            filter_word_delimiter_token=filter_word_delimiter_token,
            output_char_offsets=output_char_offsets,
        )

        text = string_output["text"]

        clean_up_tokenization_spaces = (
            clean_up_tokenization_spaces
            if clean_up_tokenization_spaces is not None
            else self.clean_up_tokenization_spaces
        )
        if clean_up_tokenization_spaces:
            text = self.clean_up_tokenization(text)

        if output_char_offsets:
            return Wav2Vec2PhonemeCTCTokenizerOutput(
                text=text, char_offsets=string_output["char_offsets"]
            )
        else:
            return text

    def decode(
        self,
        token_ids: Union[int, list[int], np.ndarray, "torch.Tensor"],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        output_char_offsets: bool = False,
        **kwargs,
    ) -> str:
        token_ids = to_py_obj(token_ids)

        return self._decode(
            token_ids=token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            output_char_offsets=output_char_offsets,
            **kwargs,
        )

    def batch_decode(
        self,
        sequences: Union[list[int], list[list[int]], np.ndarray, "torch.Tensor"],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        output_char_offsets: bool = False,
        **kwargs,
    ) -> list[str]:
        batch_decoded = [
            self.decode(
                seq,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
                output_char_offsets=output_char_offsets,
                **kwargs,
            )
            for seq in sequences
        ]
        if output_char_offsets:
            return Wav2Vec2PhonemeCTCTokenizerOutput(
                {k: [d[k] for d in batch_decoded] for k in batch_decoded[0]}
            )

        return batch_decoded

    def save_vocabulary(
        self, dst: str, filename_prefix: str | None = None
    ) -> tuple[str]:
        if not os.path.isdir(dst):
            logger.error(
                "Vocabulary path (%s) should be a directory", dst
            )
            return
        vocab_file = os.path.join(
            dst,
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


__all__ = ["Wav2Vec2CTCTokenizer", "Wav2Vec2PhonemeCTCTokenizer"]
