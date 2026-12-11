# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pcre
from huggingface_hub.constants import HF_HUB_CACHE
from packaging.version import Version

from .local_asset import normalize_legacy_metaspace
from .util import _tokenizer_file, _tokenizer_metadata


_FAST_TOKENIZER_FILE = pcre.compile(r"tokenizer\.(.*)\.json")
_TOKENIZER_COMPATIBILITY_VERSION = Version("5.26.0")


def _fast_tokenizer_file(files):
    versions = {}
    for filename in files:
        match = _FAST_TOKENIZER_FILE.search(filename)
        if match is not None:
            versions[match.group(1)] = filename

    selected = "tokenizer.json"
    for version in sorted(versions):
        if Version(version) > _TOKENIZER_COMPATIBILITY_VERSION:
            break
        selected = versions[version]
    return selected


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
    metadata = json.loads(Path(source).read_bytes())
    if not isinstance(metadata, dict):
        raise ValueError(f"Tokenicer: serialized tokenizer must be an object: {source}")
    if not normalize_legacy_metaspace(metadata):
        return None
    content = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    directory = Path(kwargs.get("cache_dir") or HF_HUB_CACHE) / "tokenicer" / "metaspace-v1"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{digest}.json"
    try:
        cached = target.read_bytes()
    except FileNotFoundError:
        cached = None
    if cached == content:
        return str(target)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f".{digest}-", delete=False) as stream:
            temporary = stream.name
            stream.write(content)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
    return str(target)
