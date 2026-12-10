# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint metadata readers shared by preprocessing and weight loading."""

import json
import os
import re
from pathlib import Path

from packaging.version import Version

from .checkpoint_paths import (
    assert_source_read_allowed,
    get_config_selection_kwargs,
    resolve_checkpoint_path,
    resolve_checkpoint_subfolder,
)


_SPECIAL_FLOATS = {
    "-Infinity": float("-inf"),
    "Infinity": float("inf"),
    "NaN": float("nan"),
}


def _decode_special_floats(value):
    if isinstance(value, dict):
        if set(value) == {"__float__"} and isinstance(value["__float__"], str):
            return _SPECIAL_FLOATS.get(value["__float__"], value)
        return {key: _decode_special_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_special_floats(item) for item in value]
    return value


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
    config = _decode_special_floats(json.loads(text, object_pairs_hook=unique_object))
    if not isinstance(config, dict):
        raise ValueError(f"Expected {filename} to contain an object")
    return config


def _read_config(root, filename, *, optional=False):
    try:
        return checkpoint_config(root, filename, optional=optional)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise OSError(f"Config file at {os.path.join(root, filename)!r} is not valid JSON.") from exc


def _read_config_file(path):
    try:
        text = path.read_text(encoding="utf-8")
        config = _decode_special_floats(json.loads(text, object_pairs_hook=unique_object))
    except FileNotFoundError:
        raise
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise OSError(f"Config file at {os.fspath(path)!r} is not valid JSON.") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Expected {path.name!r} to contain an object")
    return config


def _versioned_config_filename(filenames, config_format_version):
    cutoff = Version(config_format_version)
    versions = {
        filename.removeprefix("config.").removesuffix(".json"): filename
        for filename in filenames
        if filename != "config.json" and filename.startswith("config.") and filename.endswith(".json")
    }
    selected = "config.json"
    # Match integrated config construction's ordering until both use this reader.
    for version in sorted(versions):
        if Version(version) > cutoff:
            break
        selected = versions[version]
    return selected


def read_model_config_metadata(model_id_or_path, *, gguf_file=None, config_format_version="5.26.0", **kwargs):
    """Read standard directory or Hub config data before selecting a config class."""
    if (
        model_id_or_path is None
        or gguf_file is not None
        or "_configuration_file" in kwargs
        or "model_type" in kwargs
    ):
        return None
    selection = get_config_selection_kwargs(kwargs)
    local = os.path.isdir(model_id_or_path)
    if local:
        root = resolve_checkpoint_subfolder(model_id_or_path, selection.get("subfolder"))
    elif os.path.isfile(model_id_or_path):
        config_path = Path(model_id_or_path)
        root = config_path.parent
        assert_source_read_allowed(os.fspath(root), os.fspath(config_path))
        payload = _read_config_file(config_path)
        if "configuration_files" in payload:
            filename = _versioned_config_filename(payload["configuration_files"], config_format_version)
            if filename != config_path.name:
                payload = _read_config(root, filename)
        if "model_type" not in payload and "pretrained_cfg" in payload:
            return None
        return payload
    elif os.path.exists(model_id_or_path):
        return None
    else:
        path = _hub_config_path(os.fspath(model_id_or_path), "config.json", selection)
        if path is None:
            return None
        root = path.parent
    payload = _read_config(root, "config.json", optional=True)
    if payload is None:
        return None

    if "configuration_files" in payload:
        filename = _versioned_config_filename(payload["configuration_files"], config_format_version)
        if filename != "config.json":
            if not local:
                snapshot = root
                for _ in Path(selection.get("subfolder", "")).parts:
                    snapshot = snapshot.parent
                if snapshot.parent.name != "snapshots" or not re.fullmatch(r"[0-9a-f]{40}", snapshot.name):
                    return None
                # Resolve the version-specific config in the same snapshot as the index.
                versioned = _hub_config_path(
                    os.fspath(model_id_or_path), filename, selection | {"revision": snapshot.name},
                )
                if versioned is None:
                    raise OSError(f"Could not load {filename!r} from the checkpoint revision {snapshot.name}.")
                root = versioned.parent
            payload = _read_config(root, filename)

    # Framework compatibility can infer timm's model type from its config.
    if "model_type" not in payload and "pretrained_cfg" in payload:
        return None
    return payload


def _hub_config_path(repo_id, filename, selection):
    # Keep legacy transport options on the compatibility path.
    if any(key in selection for key in ("proxies", "resume_download", "_commit_hash")):
        return None

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HFValidationError

    token = selection.get("token", selection.get("use_auth_token"))
    options = {key: value for key, value in selection.items() if key not in {"token", "use_auth_token"}}
    try:
        return Path(hf_hub_download(repo_id, filename, token=token, **options))
    except (OSError, HFValidationError):
        # The framework compatibility path retains its existing diagnostics
        # and fallbacks for missing or inaccessible checkpoint metadata.
        return None
