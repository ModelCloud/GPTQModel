# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tokenizer input aliases and framework seams used by the tokenizer ports."""

from __future__ import annotations

from tokenizers import AddedToken


try:
    from transformers.tokenization_utils_base import (
        PreTrainedTokenizerBase as _FrameworkPreTrainedTokenizerBase,
    )
except ImportError:
    _FrameworkPreTrainedTokenizerBase = None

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
from .tokenization_python import PreTrainedTokenizer, PythonBackend
from .tokenization_tokenizers import TokenizersBackend as _PackageTokenizersBackend


if _FrameworkPreTrainedTokenizerBase is not None:
    register_tokenizer_base_compat(_FrameworkPreTrainedTokenizerBase)


def _is_framework_fast_tokenizer(instance):
    return (
        _FrameworkPreTrainedTokenizerBase is not None
        and isinstance(instance, _FrameworkPreTrainedTokenizerBase)
        and getattr(instance, "is_fast", False) is True
    )


def _is_framework_fast_tokenizer_class(cls):
    return (
        _FrameworkPreTrainedTokenizerBase is not None
        and issubclass(cls, _FrameworkPreTrainedTokenizerBase)
        and any(
            base.__module__ == "transformers.tokenization_utils_tokenizers" and base.__name__ == "TokenizersBackend"
            for base in getattr(cls, "__mro__", ())
        )
    )


if _FrameworkPreTrainedTokenizerBase is not None:

    class TokenizersBackend(_PackageTokenizersBackend, _FrameworkPreTrainedTokenizerBase):
        """Package-owned fast tokenizer backend compatible with framework checks."""

        # Compatibility is scoped to this class: framework fast backends pass the
        # package checks, while package subclasses keep normal MRO semantics.
        __compat_instance_check__ = _is_framework_fast_tokenizer
        __compat_subclass_check__ = _is_framework_fast_tokenizer_class

else:

    class TokenizersBackend(_PackageTokenizersBackend):
        """Package-owned fast tokenizer backend (framework not installed)."""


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
