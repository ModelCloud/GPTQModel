# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2025 The HuggingFace Inc. team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dia byte-level tokenizer backed by the package Python tokenizer runtime."""

from tokenizers import AddedToken

from ._framework import PythonBackend


class DiaTokenizer(PythonBackend):
    """Construct a Dia tokenizer over raw UTF-8 bytes with ``[S1]``/``[S2]``."""

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        pad_token: str | None = "<pad>",
        unk_token: str | None = "<pad>",
        max_length: int | None = 1024,
        offset: int = 0,
        **kwargs,
    ):
        pad_token = AddedToken(pad_token) if isinstance(pad_token, str) else pad_token
        unk_token = AddedToken(unk_token) if isinstance(unk_token, str) else unk_token

        self._utf_vocab_size = 2**8
        self._added_tokens_decoder = {
            0: pad_token,
            1: AddedToken("[S1]"),
            2: AddedToken("[S2]"),
        }
        self.offset = offset
        super().__init__(
            unk_token=unk_token,
            pad_token=pad_token,
            max_length=max_length,
            offset=offset,
            token_type_ids_pattern="all_zeros",
            token_type_ids_include_special_tokens=True,
            special_tokens_pattern="none",
            **kwargs,
        )

    @property
    def vocab_size(self):
        return self._utf_vocab_size

    def get_vocab(self):
        vocab = {
            self.convert_ids_to_tokens(i): i
            for i in range(self.vocab_size + self.offset)
        }
        vocab.update(self.added_tokens_encoder)
        return vocab

    def _tokenize(self, text: str) -> list[str]:
        return [chr(i) for i in text.encode("utf-8")]

    def _convert_token_to_id(self, token):
        if len(token) != 1:
            token_id = None
        else:
            token_id = ord(token) + self.offset
        return token_id

    def _convert_id_to_token(self, index):
        return chr(index - self.offset)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        bstring = b""
        for token in tokens:
            if token in self._added_tokens_decoder:
                added_token_obj = self._added_tokens_decoder[token]
                tok_string = str(added_token_obj).encode("utf-8")
            elif token in self._added_tokens_encoder:
                tok_string = token.encode("utf-8")
            else:
                tok_string = token.encode("utf-8")
            bstring += tok_string
        return bstring.decode("utf-8", errors="ignore")


__all__ = ["DiaTokenizer"]
