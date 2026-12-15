# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lazy seam for the Transformers tokenizer primitives this package uses.

The tokenizer providers still subclass framework backends and read framework
mappings. Importing them through one lazy module keeps the dependency surface
in a single place while the package-owned replacements are built out.
"""

from importlib import import_module


_EXPORTS = {
    "AddedToken": ("transformers.tokenization_utils_base", "AddedToken"),
    "AutoConfig": ("transformers", "AutoConfig"),
    "AutoTokenizer": ("transformers", "AutoTokenizer"),
    "PreTrainedModel": ("transformers", "PreTrainedModel"),
    "PreTrainedTokenizer": ("transformers.tokenization_python", "PreTrainedTokenizer"),
    "PreTrainedTokenizerBase": ("transformers", "PreTrainedTokenizerBase"),
    "PreTrainedTokenizerFast": ("transformers", "PreTrainedTokenizerFast"),
    "PythonBackend": ("transformers.tokenization_python", "PythonBackend"),
    "SLOW_TO_FAST_CONVERTERS": ("transformers.convert_slow_tokenizer", "SLOW_TO_FAST_CONVERTERS"),
    "SentencePieceExtractor": ("transformers.convert_slow_tokenizer", "SentencePieceExtractor"),
    "SpmConverter": ("transformers.convert_slow_tokenizer", "SpmConverter"),
    "TOKENIZER_MAPPING_NAMES": ("transformers.models.auto.tokenization_auto", "TOKENIZER_MAPPING_NAMES"),
    "TikTokenConverter": ("transformers.convert_slow_tokenizer", "TikTokenConverter"),
    "TokenizersBackend": ("transformers.tokenization_utils_tokenizers", "TokenizersBackend"),
    "cached_file": ("transformers.utils.hub", "cached_file"),
    "get_class_from_dynamic_module": ("transformers.dynamic_module_utils", "get_class_from_dynamic_module"),
    "tokenizer_class_from_name": ("transformers.models.auto.tokenization_auto", "tokenizer_class_from_name"),
    "tokenizers_logger": ("transformers.tokenization_utils_tokenizers", "logger"),
}


def __getattr__(name):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def resolve_tokenizer_class(name):
    """Return a named framework tokenizer class, or ``None`` when absent."""
    import transformers

    return getattr(transformers, name, None)


__all__ = sorted(_EXPORTS) + ["resolve_tokenizer_class"]
