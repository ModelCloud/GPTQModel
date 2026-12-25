# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi-VL tokenizer backed by the package-owned tiktoken engine."""

from __future__ import annotations

import os
from pathlib import Path
from shutil import copyfile
from typing import Optional, Tuple

from tokenizers import AddedToken

from gptqmodel_torch.tokenization import Encoding, load_tiktoken_bpe
from gptqmodel_torch.tokenization.bpe import bytes_to_unicode
from gptqmodel_torch.tokenization.kimi_decode import KimiNativeDecodeMixin

from ..runtime import PythonBackend


VOCAB_FILES_NAMES = {"vocab_file": "tiktoken.model"}


class KimiVLTokenizer(KimiNativeDecodeMixin, PythonBackend):
    """Tokenize released Kimi-VL text using checkpoint-owned BPE ranks."""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]

    pat_str = "|".join(
        [
            r"""[\p{Han}]+""",
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
            r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
            r"""\p{N}{1,3}""",
            r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
            r"""\s*[\r\n]+""",
            r"""\s+(?!\S)""",
            r"""\s+""",
        ]
    )

    DEFAULT_SPECIAL_TOKENS = {
        "<|im_system|>": 163594,
        "<|im_middle|>": 163601,
        "<|im_end|>": 163586,
        "<|im_user|>": 163587,
        "<|im_assistant|>": 163588,
        "<|media_start|>": 163602,
        "<|media_content|>": 163603,
        "<|media_end|>": 163604,
        "<|media_pad|>": 163605,
    }

    def __init__(
        self,
        vocab_file,
        special_tokens=None,
        bos_token=None,
        eos_token=None,
        unk_token=None,
        pad_token=None,
        additional_special_tokens=None,
        added_tokens_decoder=None,
        **kwargs,
    ):
        if vocab_file is None or not os.path.isfile(vocab_file):
            raise OSError(f"Kimi-VL requires a local tiktoken.model asset: {vocab_file!r}")

        self.vocab_file = str(vocab_file)
        if special_tokens is None:
            special_tokens = dict(self.DEFAULT_SPECIAL_TOKENS)
        if not isinstance(special_tokens, dict):
            raise TypeError("special_tokens must be a mapping of token text to integer ID")
        mapping = {str(token): int(index) for token, index in special_tokens.items()}
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("special_tokens must use unique token IDs")

        normalized_added = {}
        if added_tokens_decoder:
            for index, token in added_tokens_decoder.items():
                index = int(index)
                content = token.content if isinstance(token, AddedToken) else str(token)
                normalized_added[index] = AddedToken(content, special=True, normalized=False)
                if content not in mapping:
                    mapping[content] = index

        mergeable_ranks = load_tiktoken_bpe(self.vocab_file)
        self.special_tokens = mapping
        self.model = Encoding(
            name=Path(self.vocab_file).name,
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.n_words = int(self.model.n_vocab)

        byte_encoder = bytes_to_unicode()
        self.byte_encoder = byte_encoder
        self.byte_decoder = {value: key for key, value in byte_encoder.items()}
        self.decoder = {
            index: "".join(byte_encoder[byte] for byte in token)
            for token, index in mergeable_ranks.items()
        }
        self.decoder.update({index: token for token, index in self.special_tokens.items()})
        self.encoder = {text: index for index, text in self.decoder.items()}

        if additional_special_tokens is None:
            reserved = {bos_token, eos_token, unk_token, pad_token}
            additional_special_tokens = [
                token
                for token, _ in sorted(self.special_tokens.items(), key=lambda item: item[1])
                if token not in reserved
            ]
        elif isinstance(additional_special_tokens, str):
            additional_special_tokens = [additional_special_tokens]
        else:
            additional_special_tokens = list(additional_special_tokens)

        for token in (bos_token, eos_token, unk_token, pad_token, *additional_special_tokens):
            if token is not None and str(token) not in self.special_tokens:
                raise ValueError(f"Special token {str(token)!r} is absent from special_tokens")

        if normalized_added:
            added_tokens_decoder = normalized_added
        else:
            added_tokens_decoder = {
                index: AddedToken(token, special=True, normalized=False)
                for token, index in self.special_tokens.items()
            }

        self.bos_id = self.special_tokens.get(str(bos_token)) if bos_token is not None else None
        self.eos_id = self.special_tokens.get(str(eos_token)) if eos_token is not None else None
        self.pad_id = self.special_tokens.get(str(pad_token)) if pad_token is not None else None
        self.unk_id = self.special_tokens.get(str(unk_token)) if unk_token is not None else None

        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            additional_special_tokens=additional_special_tokens,
            added_tokens_decoder=added_tokens_decoder,
            special_tokens=dict(self.special_tokens),
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        return self.n_words

    def _encode_text(self, text: str, allow_special_tokens: bool) -> list[int]:
        max_chars = 400_000
        max_run = 25_000
        ids: list[int] = []
        for start in range(0, len(text), max_chars):
            for piece in self._split_whitespaces_or_nonwhitespaces(
                text[start : start + max_chars], max_run
            ):
                if allow_special_tokens:
                    ids.extend(
                        self.model.encode(
                            piece,
                            allowed_special="all",
                            disallowed_special=(),
                        )
                    )
                else:
                    ids.extend(
                        self.model.encode(
                            piece,
                            allowed_special=(),
                            disallowed_special=(),
                        )
                    )
        return ids

    def encode(self, text: str, allow_special_tokens: bool = True, **kwargs) -> list[int]:
        if kwargs:
            return self._encode_with_transformers_options(
                text, allow_special_tokens, kwargs
            )
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self._encode_text(text, allow_special_tokens)

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        return [self.decoder[token] for token in self.encode(text, **kwargs)]

    def _convert_token_to_id(self, token: str) -> int:
        return self.encoder.get(token, self.unk_id if self.unk_id is not None else -1)

    def _convert_id_to_token(self, index: int) -> str:
        return self.decoder[index]

    @staticmethod
    def clean_up_tokenization(out_string: str) -> str:
        return out_string

    def save_vocabulary(
        self, save_directory: str, filename_prefix: Optional[str] = None
    ) -> Tuple[str]:
        if not os.path.isdir(save_directory):
            raise ValueError(f"Vocabulary path ({save_directory}) should be a directory")
        out_vocab_file = os.path.join(
            save_directory,
            (filename_prefix + "-" if filename_prefix else "")
            + VOCAB_FILES_NAMES["vocab_file"],
        )
        if (
            os.path.abspath(self.vocab_file) != os.path.abspath(out_vocab_file)
            and os.path.isfile(self.vocab_file)
        ):
            copyfile(self.vocab_file, out_vocab_file)
        return (out_vocab_file,)


__all__ = ["KimiVLTokenizer"]
