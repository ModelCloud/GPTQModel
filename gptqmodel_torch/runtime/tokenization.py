# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer input aliases, package backends and compatibility seams."""

from __future__ import annotations

from tokenizers import AddedToken

from .tokenization_base import (
    TOKENIZER_CONFIG_FILE,
    BatchEncoding,
    EncodedInput,
    EncodedInputPair,
    PreTokenizedInput,
    PreTokenizedInputPair,
    PreTrainedTokenizerBase,
    TextInput,
    TextInputPair,
    _get_prepend_scheme,
)
from .tokenization_python import PreTrainedTokenizer, PythonBackend
from .tokenization_tokenizers import TokenizersBackend as _PackageTokenizersBackend


class TokenizersBackend(_PackageTokenizersBackend):
    """Package-owned fast tokenizer backend."""


PreTrainedTokenizerFast = TokenizersBackend


__all__ = [
    "AddedToken",
    "BatchEncoding",
    "EncodedInput",
    "EncodedInputPair",
    "PreTokenizedInput",
    "PreTokenizedInputPair",
    "PreTrainedTokenizer",
    "PreTrainedTokenizerBase",
    "PreTrainedTokenizerFast",
    "PythonBackend",
    "TOKENIZER_CONFIG_FILE",
    "TextInput",
    "TextInputPair",
    "TokenizersBackend",
    "_get_prepend_scheme",
]
