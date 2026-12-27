# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer input aliases, package backends and shared types."""

from __future__ import annotations

from tokenizers import AddedToken

from .tokenization_base import (
    TOKENIZER_CONFIG_FILE,
    BatchEncoding,
    EncodedInput,
    EncodedInputPair,
    PreTokenizedInput,
    PreTokenizedInputPair,
    TextInput,
    TextInputPair,
    TokenizerBase,
    _get_prepend_scheme,
)
from .tokenization_python import PythonBackend
from .tokenization_tokenizers import TokenizersBackend


__all__ = [
    "AddedToken",
    "BatchEncoding",
    "EncodedInput",
    "EncodedInputPair",
    "PreTokenizedInput",
    "PreTokenizedInputPair",
    "TokenizerBase",
    "PythonBackend",
    "TOKENIZER_CONFIG_FILE",
    "TextInput",
    "TextInputPair",
    "TokenizersBackend",
    "_get_prepend_scheme",
]
