# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Local checkpoint metadata readers shared by preprocessing and weight loading."""

import json
import os
from pathlib import Path

from .checkpoint_paths import assert_source_read_allowed, resolve_checkpoint_path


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
