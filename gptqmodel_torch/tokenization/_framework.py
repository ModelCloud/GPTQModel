# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lazy seam for the package-owned tokenizer primitives this package uses.

``AutoConfig`` and ``AutoTokenizer`` route through package-owned code
(``gptqmodel.models.ports.native.auto`` and the package tokenizer registry).
``AutoTokenizer`` never imports Transformers: checkpoints whose tokenizer class
is not package-owned, framework-only options such as ``tokenizer_type`` or
``mistral_format``, and positional initializer arguments raise a clear error
telling the caller to port the tokenizer class or load it through
``trust_remote_code`` / a dynamic module.

All ``_EXPORTS`` entries route to package-owned runtime modules.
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


def _unsupported_checkpoint_reason(path, kwargs):
    """Return why ``path`` is not package-handled, or ``None`` when it is."""
    if not isinstance(path, (str, os.PathLike)):
        return f"`{path}` is not a checkpoint path or model identifier"
    if kwargs.get("tokenizer_type") is not None:
        return "the `tokenizer_type` option is not package-owned"
    if kwargs.get("mistral_format") is not None:
        return "the `mistral_format` option is not package-owned"
    tokenizer_config = _tokenizer_config(path, kwargs)
    declared = tokenizer_config.get("tokenizer_class")
    if isinstance(declared, str) and declared:
        if _declared_tokenizer_available(declared):
            return None
        return f"tokenizer class `{declared}` is not package-owned"
    model_type = _checkpoint_model_type(path, kwargs)
    if model_type is not None:
        mapped = TOKENIZER_MAPPING_NAMES.get(model_type)
        if isinstance(mapped, str) and mapped:
            if _declared_tokenizer_available(mapped):
                return None
            return f"tokenizer class `{mapped}` mapped from model_type `{model_type}` is not package-owned"
    return None


class _PackageAutoTokenizer:
    """Package-owned ``AutoTokenizer`` that only resolves package-owned classes."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *inputs, **kwargs):
        if inputs:
            raise ValueError(
                "AutoTokenizer.from_pretrained does not accept positional initializer arguments: "
                "tokenizer classes are package-owned. Port the tokenizer class into "
                "`gptqmodel_torch.tokenization` or load it through `trust_remote_code=True` / "
                "`get_class_from_dynamic_module`."
            )
        reason = _unsupported_checkpoint_reason(pretrained_model_name_or_path, kwargs)
        if reason is not None:
            raise ValueError(
                f"Cannot load tokenizer for `{pretrained_model_name_or_path}`: {reason}. "
                "Port the tokenizer class into `gptqmodel_torch.tokenization` or load it through "
                "`trust_remote_code=True` / `get_class_from_dynamic_module`."
            )
        from gptqmodel.models.ports.native.auto import NativeTokenizer

        return NativeTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)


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
