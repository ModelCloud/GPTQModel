# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer input aliases and framework seams used by the tokenizer ports."""

from __future__ import annotations

from tokenizers import AddedToken
from transformers.tokenization_python import PreTrainedTokenizer, PythonBackend
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.tokenization_utils_tokenizers import PreTrainedTokenizerFast, TokenizersBackend

from .tokenization_base import BatchEncoding, _get_prepend_scheme


TextInput = str
PreTokenizedInput = list[str]
TextInputPair = tuple[str, str]
PreTokenizedInputPair = tuple[list[str], list[str]]
EncodedInput = list[int]
EncodedInputPair = tuple[list[int], list[int]]

TOKENIZER_CONFIG_FILE = "tokenizer_config.json"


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
