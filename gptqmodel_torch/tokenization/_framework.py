# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lazy seam for the Transformers tokenizer primitives this package uses.

The tokenizer providers still subclass framework backends and read framework
mappings. Importing them through one lazy module keeps the dependency surface
in a single place while the package-owned replacements are built out.
"""

from importlib import import_module

from ._tokenizer_classes import TOKENIZER_MAPPING_NAMES, tokenizer_class_from_name


_EXPORTS = {
    "AutoConfig": ("transformers", "AutoConfig"),
    "AutoTokenizer": ("transformers", "AutoTokenizer"),
    "FrameworkPreTrainedTokenizerBase": ("transformers", "PreTrainedTokenizerBase"),
    "PreTrainedTokenizerBase": (
        "gptqmodel.models.ports.runtime.tokenization",
        "PreTrainedTokenizerBase",
    ),
    "PythonBackend": ("gptqmodel.models.ports.runtime.tokenization", "PythonBackend"),
    "SLOW_TO_FAST_CONVERTERS": ("transformers.convert_slow_tokenizer", "SLOW_TO_FAST_CONVERTERS"),
    "SentencePieceExtractor": ("transformers.convert_slow_tokenizer", "SentencePieceExtractor"),
    "SpmConverter": ("transformers.convert_slow_tokenizer", "SpmConverter"),
    "TikTokenConverter": ("transformers.convert_slow_tokenizer", "TikTokenConverter"),
    "TokenizersBackend": ("transformers.tokenization_utils_tokenizers", "TokenizersBackend"),
    "get_class_from_dynamic_module": ("transformers.dynamic_module_utils", "get_class_from_dynamic_module"),
}


def __getattr__(name):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


__all__ = sorted(_EXPORTS) + ["TOKENIZER_MAPPING_NAMES", "tokenizer_class_from_name"]
