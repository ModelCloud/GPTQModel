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
    ensure_framework_tokenizer_base,
)
from .tokenization_python import PreTrainedTokenizer, PythonBackend
from .tokenization_tokenizers import TokenizersBackend as _PackageTokenizersBackend


ensure_framework_tokenizer_base()


def _is_framework_fast_tokenizer(instance):
    return _is_framework_fast_tokenizer_class(type(instance))


def _is_framework_fast_tokenizer_class(cls):
    return any(
        base.__module__ == "transformers.tokenization_utils_tokenizers" and base.__name__ == "TokenizersBackend"
        for base in getattr(cls, "__mro__", ())
    )


class TokenizersBackend(_PackageTokenizersBackend):
    """Package-owned fast tokenizer backend compatible with framework checks."""

    # Compatibility is scoped to this class: framework fast backends pass the
    # package checks, while package subclasses keep normal MRO semantics.
    __compat_instance_check__ = _is_framework_fast_tokenizer
    __compat_subclass_check__ = _is_framework_fast_tokenizer_class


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
