# Adapted from huggingface/transformers v5.26.0 (Apache-2.0).
# Copyright 2018 T5 Authors and HuggingFace Inc. team.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""T5 tokenizer backed by the package-owned tokenizers backend."""

import pcre
from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import Unigram

from ._framework import TokenizersBackend


VOCAB_FILES_NAMES = {"vocab_file": "spiece.model", "tokenizer_file": "tokenizer.json"}
_EXTRA_ID_RE = pcre.compile(r"<extra_id_\d+>")


class T5Tokenizer(TokenizersBackend):
    """Construct a T5 tokenizer backed by a Unigram tokenizer."""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]
    model = Unigram

    def __init__(
        self,
        vocab: str | list[tuple[str, float]] | None = None,
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        _spm_precompiled_charsmap=None,
        extra_ids=100,
        additional_special_tokens=None,
        **kwargs,
    ):
        self._extra_ids = extra_ids

        if additional_special_tokens is not None:
            additional_special_tokens = list(additional_special_tokens)
            extra_tokens = [
                token
                for token in additional_special_tokens
                if "<extra_id_" in str(token)
            ]
            if len(extra_tokens) < 1:
                additional_special_tokens += [
                    f"<extra_id_{i}>" for i in range(extra_ids)
                ]
            elif extra_ids > 0 and extra_ids != len(extra_tokens):
                raise ValueError(
                    f"Both extra_ids ({extra_ids}) and additional_special_tokens ({additional_special_tokens}) are"
                    " provided to T5Tokenizer. In this case the additional_special_tokens must include the extra_ids"
                    " tokens"
                )
        else:
            extra_tokens = [f"<extra_id_{i}>" for i in range(extra_ids)]
            additional_special_tokens = extra_tokens

        if vocab is not None:
            self._vocab_scores = vocab
        else:
            self._vocab_scores = [
                (str(pad_token), 0.0),
                (str(eos_token), 0.0),
                (str(unk_token), 0.0),
                ("▁", -2.0),
            ]
            for i in range(extra_ids - 1, -1, -1):
                self._vocab_scores.append((f"<extra_id_{i}>", 0.0))

        self._tokenizer = Tokenizer(
            Unigram(
                self._vocab_scores,
                unk_id=2,
                byte_fallback=False,
            )
        )

        if _spm_precompiled_charsmap is not None:
            self._tokenizer.normalizer = normalizers.Precompiled(
                _spm_precompiled_charsmap
            )

        self._tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.WhitespaceSplit(),
                pre_tokenizers.Metaspace(
                    replacement="▁", prepend_scheme="always", split=True
                ),
            ]
        )
        self._tokenizer.decoder = decoders.Metaspace(
            replacement="▁", prepend_scheme="always", split=True
        )

        super().__init__(
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            extra_ids=extra_ids,
            additional_special_tokens=additional_special_tokens,
            **kwargs,
        )

        self._tokenizer.post_processor = processors.TemplateProcessing(
            single=["$A", "</s>"],
            pair=["$A", "</s>", "$B", "</s>"],
            special_tokens=[
                ("</s>", self.eos_token_id),
            ],
        )

    def get_sentinel_tokens(self):
        """Get the list of sentinel tokens from additional_special_tokens."""
        return list(
            set(
                filter(
                    lambda token: bool(_EXTRA_ID_RE.search(token)),
                    self.additional_special_tokens,
                )
            )
        )

    def get_sentinel_token_ids(self):
        """Get the token IDs for sentinel tokens."""
        return [
            self.convert_tokens_to_ids(token)
            for token in self.get_sentinel_tokens()
        ]


__all__ = ["T5Tokenizer"]
