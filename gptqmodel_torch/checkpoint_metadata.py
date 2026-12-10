# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Local checkpoint metadata readers shared by preprocessing and weight loading."""

import json
import os
from pathlib import Path

from .checkpoint_paths import assert_source_read_allowed, resolve_checkpoint_path, resolve_checkpoint_subfolder


def source_file(directory, name):
    path = resolve_checkpoint_path(directory, name, follow_symlinks=False)
    assert_source_read_allowed(os.fspath(directory), path)
    return Path(path)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint metadata key: {key}")
        result[key] = value
    return result


def checkpoint_config(directory, filename="config.json", *, optional=False):
    """Read a local config using the same symlink policy as checkpoint tensors."""
    path = source_file(directory, filename)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if optional and not path.is_symlink():
            return None
        raise
    config = json.loads(text, object_pairs_hook=unique_object)
    if not isinstance(config, dict):
        raise ValueError(f"Expected {filename} to contain an object")
    return config


def local_model_config(model_id_or_path, *, subfolder=None, gguf_file=None, **kwargs):
    """Return standard local config data, or defer to the caller's compatibility reader."""
    if (
        model_id_or_path is None
        or gguf_file is not None
        or "_configuration_file" in kwargs
        or "model_type" in kwargs
        or not os.path.isdir(model_id_or_path)
    ):
        return None
    root = resolve_checkpoint_subfolder(model_id_or_path, subfolder)
    try:
        payload = checkpoint_config(root, optional=True)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise OSError(f"Config file at {os.path.join(root, 'config.json')!r} is not valid JSON.") from exc
    if payload is None or "configuration_files" in payload:
        return None
    # Framework compatibility can infer timm's model type from its config.
    if "model_type" not in payload and "pretrained_cfg" in payload:
        return None
    return payload
