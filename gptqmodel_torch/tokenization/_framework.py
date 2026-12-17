# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lazy seam for the Transformers tokenizer primitives this package uses.

``AutoConfig`` and ``AutoTokenizer`` route through package-owned code
(``gptqmodel.models.ports.native.auto`` and the package tokenizer registry).
``AutoTokenizer`` keeps a lazy ``transformers.AutoTokenizer`` fallback for
checkpoint-declared classes the package does not own yet and for callers that
pass positional initializer arguments.

All ``_EXPORTS`` entries route to package-owned runtime modules. The only
remaining framework lookup is the lazy ``transformers.AutoTokenizer`` fallback
for tokenizer classes the package does not own yet, which requires
``transformers`` to be installed.
"""

import os
from importlib import import_module

from ._tokenizer_classes import (
    TOKENIZER_MAPPING_NAMES,
    package_tokenizer_class_from_name,
    tokenizer_class_from_name,
)


_EXPORTS = {
    "PreTrainedTokenizerBase": (
        "gptqmodel.models.ports.runtime.tokenization",
        "PreTrainedTokenizerBase",
    ),
    "_get_prepend_scheme": (
        "gptqmodel.models.ports.runtime.tokenization",
        "_get_prepend_scheme",
    ),
    "PythonBackend": ("gptqmodel.models.ports.runtime.tokenization", "PythonBackend"),
    "SLOW_TO_FAST_CONVERTERS": (
        "gptqmodel.models.ports.runtime.tokenization_converters",
        "SLOW_TO_FAST_CONVERTERS",
    ),
    "SentencePieceExtractor": (
        "gptqmodel.models.ports.runtime.tokenization_converters",
        "SentencePieceExtractor",
    ),
    "SpmConverter": (
        "gptqmodel.models.ports.runtime.tokenization_converters",
        "SpmConverter",
    ),
    "TikTokenConverter": (
        "gptqmodel.models.ports.runtime.tokenization_converters",
        "TikTokenConverter",
    ),
    "TokenizersBackend": ("gptqmodel.models.ports.runtime.tokenization", "TokenizersBackend"),
    "get_class_from_dynamic_module": ("gptqmodel.utils.remote_code", "get_class_from_dynamic_module"),
}

_SELECTION_KEYS = (
    "revision",
    "subfolder",
    "token",
    "cache_dir",
    "local_files_only",
    "force_download",
    "proxies",
)


def _package_owns_tokenizer_class(name):
    return package_tokenizer_class_from_name(name) is not None


def _tokenizer_config(path, kwargs):
    from gptqmodel.models.ports.native.auto import get_tokenizer_config

    selection = {key: kwargs[key] for key in _SELECTION_KEYS if key in kwargs}
    return get_tokenizer_config(path, **selection)


def _checkpoint_model_type(path, kwargs):
    config = kwargs.get("config")
    model_type = getattr(config, "model_type", None) if config is not None else None
    if isinstance(model_type, str) and model_type:
        return model_type
    from gptqmodel_torch.checkpoint_metadata import read_model_config_metadata

    selection = {key: kwargs[key] for key in _SELECTION_KEYS if key in kwargs}
    if "gguf_file" in kwargs:
        selection["gguf_file"] = kwargs["gguf_file"]
    payload = read_model_config_metadata(path, **selection)
    if isinstance(payload, dict):
        model_type = payload.get("model_type")
        if isinstance(model_type, str) and model_type:
            return model_type
    return None


def _declared_tokenizer_available(declared):
    if _package_owns_tokenizer_class(declared):
        return True
    if declared.endswith("Fast") and _package_owns_tokenizer_class(declared[:-4]):
        return True
    return _package_owns_tokenizer_class(declared + "Fast")


def _package_handles_checkpoint(path, kwargs):
    if not isinstance(path, (str, os.PathLike)):
        return False
    # Transformers' AutoTokenizer owns these explicit class-selection options.
    if kwargs.get("tokenizer_type") is not None or kwargs.get("mistral_format") is not None:
        return False
    try:
        tokenizer_config = _tokenizer_config(path, kwargs)
        declared = tokenizer_config.get("tokenizer_class")
        if isinstance(declared, str) and declared:
            return _declared_tokenizer_available(declared)
        model_type = _checkpoint_model_type(path, kwargs)
        if model_type is not None:
            mapped = TOKENIZER_MAPPING_NAMES.get(model_type)
            if isinstance(mapped, str) and mapped:
                return _declared_tokenizer_available(mapped)
        return True
    except Exception:
        # Let the framework loader surface repository and network errors.
        return False


class _PackageAutoTokenizer:
    """Package-owned ``AutoTokenizer`` with a framework fallback for unported classes."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *inputs, **kwargs):
        if not inputs and _package_handles_checkpoint(pretrained_model_name_or_path, kwargs):
            from gptqmodel.models.ports.native.auto import NativeTokenizer

            return NativeTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
        # The package registry does not own this checkpoint's declared tokenizer
        # class (or the caller supplied positional init arguments).
        try:
            transformers = import_module("transformers")
        except ImportError as exc:
            raise ImportError(
                f"Cannot load tokenizer `{pretrained_model_name_or_path}` without the `transformers` package: "
                "its tokenizer class is not package-owned or the call uses framework-only options."
            ) from exc
        framework_auto_tokenizer = getattr(transformers, "AutoTokenizer")
        return framework_auto_tokenizer.from_pretrained(pretrained_model_name_or_path, *inputs, **kwargs)


AutoTokenizer = _PackageAutoTokenizer


def __getattr__(name):
    if name == "AutoConfig":
        from gptqmodel.models.ports.native.auto import AutoConfig

        globals()[name] = AutoConfig
        return AutoConfig
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


__all__ = sorted(_EXPORTS) + [
    "AutoConfig",
    "AutoTokenizer",
    "TOKENIZER_MAPPING_NAMES",
    "tokenizer_class_from_name",
]
