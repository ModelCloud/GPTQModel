# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-SW3 SentencePiece tokenizer backed by the package SentencePiece engine."""

from __future__ import annotations

import logging
import unicodedata
from typing import Any, Union

import pcre

from .engines.sentencepiece_backend import SentencePieceBackend


logger = logging.getLogger(__name__)

VOCAB_FILES_NAMES = {"vocab_file": "spiece.model"}


class GPTSw3Tokenizer(SentencePieceBackend):
    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]
    is_fast = False

    def __init__(
        self,
        vocab_file,
        do_lower_case=False,
        remove_space=False,
        keep_accents=False,
        pad_token=None,
        unk_token=None,
        eos_token=None,
        bos_token=None,
        sp_model_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        name_or_path = kwargs.get("name_or_path")
        if name_or_path is None:
            logger.warning(
                "name_or_path not provided, will work for all GPTSw3 models except gpt-sw3-7b,"
                " you are testing the model, this can safely be ignored"
            )
            name_or_path = "None"

        eos_token = "<|endoftext|>" if eos_token is None else eos_token
        unk_token = "<unk>" if unk_token is None else unk_token
        if "gpt-sw3-7b" in name_or_path:
            pad_token = unk_token if pad_token is None else pad_token
            bos_token = eos_token if bos_token is None else bos_token
        else:
            pad_token = "<pad>" if pad_token is None else pad_token
            bos_token = "<s>" if bos_token is None else bos_token

        self.do_lower_case = do_lower_case
        self.remove_space = remove_space
        self.keep_accents = keep_accents

        self.whitespaces = {
            "\u0020",
            "\u2002",
            "\u2003",
            "\u2005",
            "\u2008",
            "\u2009",
            "\u200a",
            "\u202f",
            "\u3000",
            "\ufffc",
            "\u0084",
        }
        self.non_printing_characters_re = pcre.compile(
            f"[{''.join(map(chr, list(range(0, 9)) + list(range(11, 32)) + list(range(127, 160)) + [160, 173, 8203]))}]"
        )

        kwargs["sp_model_kwargs"] = sp_model_kwargs if sp_model_kwargs is not None else {}
        super().__init__(
            vocab_file=vocab_file,
            do_lower_case=do_lower_case,
            remove_space=remove_space,
            keep_accents=keep_accents,
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            special_tokens_pattern="none",
            **kwargs,
        )

    def preprocess_text(self, text: str) -> str:
        text = self.non_printing_characters_re.sub("", text)
        text = "".join(
            char if char not in self.whitespaces else " " for char in text
        )
        return unicodedata.normalize("NFC", text)

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        text = self.preprocess_text(text)
        return self.sp_model.encode(text, out_type=str)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        all_special_tokens = set(self.all_special_tokens)
        current_sub_tokens = []
        out_string = ""
        prev_is_special = False
        for token in tokens:
            if token in all_special_tokens:
                if not prev_is_special:
                    out_string += " "
                out_string += self.sp_model.decode(current_sub_tokens) + token
                prev_is_special = True
                current_sub_tokens = []
            else:
                current_sub_tokens.append(token)
                prev_is_special = False
        out_string += self.sp_model.decode(current_sub_tokens)
        return out_string

    def encode_fast(
        self, text: str | list[str], return_tensors: str | bool = False
    ) -> Union[list[int], list[list[int]], Any]:
        if isinstance(text, str):
            text = self.preprocess_text(text)
            token_ids = self.sp_model.encode(text)
        else:
            text = [self.preprocess_text(item) for item in text]
            token_ids = self.sp_model.encode(text)

        if return_tensors is True or return_tensors == "pt":
            import torch

            token_ids = torch.tensor(token_ids)
        return token_ids

    def decode_fast(self, token_ids: int | list[int]) -> str:
        return self.sp_model.decode(token_ids)


__all__ = ["GPTSw3Tokenizer"]
