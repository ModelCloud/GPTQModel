# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import os

from huggingface_hub.constants import HF_HUB_CACHE
from tokenicer.local_asset import (
    fast_tokenizer_file,
    prepare_serialized_tokenizer_file,
)

from .util import _tokenizer_file, _tokenizer_metadata


_TOKENIZER_COMPATIBILITY_VERSION = (5, 26, 0)


def _fast_tokenizer_file(files):
    return fast_tokenizer_file(files, compatibility=_TOKENIZER_COMPATIBILITY_VERSION)


def serialized_tokenizer_file(path, **kwargs):
    if "tokenizer_file" in kwargs:
        return kwargs["tokenizer_file"]
    if not isinstance(path, (str, os.PathLike)):
        return None
    if os.path.isfile(path):
        return os.fspath(path) if os.fspath(path).endswith(".json") else None
    metadata = _tokenizer_metadata(path, "tokenizer_config.json", **kwargs)
    filename = _fast_tokenizer_file(metadata["fast_tokenizer_files"]) if "fast_tokenizer_files" in metadata else "tokenizer.json"
    return _tokenizer_file(path, filename, **kwargs)


def prepare_serialized_tokenizer(path, **kwargs):
    if "tokenizer_file" in kwargs or "tokenizer_object" in kwargs or kwargs.get("gguf_file") is not None:
        return None
    source = serialized_tokenizer_file(path, **kwargs)
    if source is None:
        return None
    return prepare_serialized_tokenizer_file(
        source,
        cache_dir=kwargs.get("cache_dir") or HF_HUB_CACHE,
    )
