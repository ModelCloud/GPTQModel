# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer input aliases and framework seams used by the tokenizer ports."""

from __future__ import annotations

from tokenizers import AddedToken
from transformers.tokenization_python import PreTrainedTokenizer, PythonBackend
from transformers.tokenization_utils_base import PreTrainedTokenizerBase as _FrameworkPreTrainedTokenizerBase
from transformers.tokenization_utils_tokenizers import PreTrainedTokenizerFast, TokenizersBackend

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
    register_tokenizer_base_compat,
)


register_tokenizer_base_compat(_FrameworkPreTrainedTokenizerBase)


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
