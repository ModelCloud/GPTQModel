# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint metadata readers shared by preprocessing and weight loading."""

import json
import os
from pathlib import Path

from .checkpoint_paths import (
    assert_source_read_allowed,
    get_config_selection_kwargs,
    resolve_checkpoint_path,
    resolve_checkpoint_subfolder,
)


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


def read_model_config_metadata(model_id_or_path, *, gguf_file=None, **kwargs):
    """Read standard directory or Hub config data before selecting a config class."""
    if (
        model_id_or_path is None
        or gguf_file is not None
        or "_configuration_file" in kwargs
        or "model_type" in kwargs
    ):
        return None
    selection = get_config_selection_kwargs(kwargs)
    if os.path.isdir(model_id_or_path):
        root = resolve_checkpoint_subfolder(model_id_or_path, selection.get("subfolder"))
    elif os.path.exists(model_id_or_path):
        # Explicit local config filenames use the compatibility reader.
        return None
    else:
        root = _hub_config_directory(os.fspath(model_id_or_path), selection)
        if root is None:
            return None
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


def _hub_config_directory(repo_id, selection):
    # Keep legacy transport options on the compatibility path.
    if any(key in selection for key in ("proxies", "resume_download", "_commit_hash")):
        return None

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HFValidationError

    token = selection.get("token", selection.get("use_auth_token"))
    options = {key: value for key, value in selection.items() if key not in {"token", "use_auth_token"}}
    try:
        config_path = hf_hub_download(repo_id, "config.json", token=token, **options)
    except (OSError, HFValidationError):
        # The framework compatibility path retains its existing diagnostics
        # and fallbacks for missing or inaccessible checkpoint metadata.
        return None
    return Path(config_path).parent
