# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint metadata readers shared by preprocessing and weight loading."""

import json
import os
from pathlib import Path

import pcre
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

_GGUF_COMMON_FIELDS = {
    "context_length": "max_position_embeddings",
    "block_count": "num_hidden_layers",
    "feed_forward_length": "intermediate_size",
    "embedding_length": "hidden_size",
    "attention.head_count": "num_attention_heads",
    "attention.head_count_kv": "num_key_value_heads",
    "attention.layer_norm_rms_epsilon": "rms_norm_eps",
    "vocab_size": "vocab_size",
}

_GGUF_CONFIG_FIELDS = {
    "llama": _GGUF_COMMON_FIELDS | {
        "rope.dimension_count": "head_dim",
        "rope.freq_base": "rope_theta",
    },
    "mistral": _GGUF_COMMON_FIELDS | {
        "rope.dimension_count": "head_dim",
        "rope.freq_base": "rope_theta",
    },
    "gemma2": {
        "context_length": "max_position_embeddings",
        "block_count": "num_hidden_layers",
        "feed_forward_length": "intermediate_size",
        "embedding_length": "hidden_size",
        "rope.freq_base": "rope_theta",
        "attention.key_length": "head_dim",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads",
        "attention.layer_norm_rms_epsilon": "rms_norm_eps",
        "attention.sliding_window": "sliding_window",
        "vocab_size": "vocab_size",
    },
    "qwen2": _GGUF_COMMON_FIELDS | {"rope.freq_base": "rope_theta"},
    "qwen3": _GGUF_COMMON_FIELDS | {
        "attention.key_length": "head_dim",
        "attention.value_length": "head_dim",
        "rope.freq_base": "rope_theta",
    },
    "phi3": _GGUF_COMMON_FIELDS | {"rope.freq_base": "rope_theta"},
    "gpt2": {
        "context_length": "n_positions",
        "block_count": "n_layer",
        "feed_forward_length": "n_inner",
        "embedding_length": "n_embd",
        "attention.head_count": "n_head",
        "attention.layer_norm_epsilon": "layer_norm_epsilon",
        "vocab_size": "vocab_size",
    },
    "gemma3": {
        "context_length": "max_position_embeddings",
        "block_count": "num_hidden_layers",
        "feed_forward_length": "intermediate_size",
        "embedding_length": "hidden_size",
        "rope.freq_base": "rope_theta",
        "attention.key_length": "head_dim",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads",
        "attention.layer_norm_rms_epsilon": "rms_norm_eps",
        "attention.sliding_window": "sliding_window",
        "vocab_size": "vocab_size",
    },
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


def read_gguf_config(path):
    """Translate supported GGUF architecture metadata into config fields."""
    from .gguf_metadata import read_gguf_metadata

    wanted_fields = {
        "general.architecture",
        "general.name",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.unknown_token_id",
    }
    for architecture, mapping in _GGUF_CONFIG_FIELDS.items():
        wanted_fields.update(f"{architecture}.{source}" for source in mapping)
    metadata, tensors = read_gguf_metadata(path, wanted_fields=wanted_fields)
    architecture = metadata.get("general.architecture")
    if architecture is None:
        return None
    fields = _GGUF_CONFIG_FIELDS.get(architecture)
    if fields is None:
        return None

    model_type = architecture
    if architecture == "llama" and "mistral" in str(metadata.get("general.name", "")).lower():
        model_type = "mistral"
    elif architecture == "gemma3":
        model_type = "gemma3_text"
    payload = {"model_type": model_type}
    for source, target in fields.items():
        key = f"{architecture}.{source}"
        if key in metadata:
            value = metadata[key]
            if architecture == "qwen3" and target == "head_dim":
                if type(value) is not int or value <= 0 or payload.get(target, value) != value:
                    raise ValueError("Qwen3 GGUF requires equal, positive integer attention key and value lengths.")
            payload[target] = value
    for source, target in {
        "tokenizer.ggml.bos_token_id": "bos_token_id",
        "tokenizer.ggml.eos_token_id": "eos_token_id",
        "tokenizer.ggml.padding_token_id": "pad_token_id",
        "tokenizer.ggml.unknown_token_id": "unk_token_id",
    }.items():
        if source in metadata:
            payload[target] = metadata[source]

    if "vocab_size" not in payload and "token_embd.weight" in tensors:
        payload["vocab_size"] = max(tensors["token_embd.weight"])
    payload["tie_word_embeddings"] = "output.weight" not in tensors
    return payload


def read_model_config_metadata(model_id_or_path, *, gguf_file=None, config_format_version="5.26.0", **kwargs):
    """Read standard directory or Hub config data before selecting a config class."""
    if (
        model_id_or_path is None
        or "_configuration_file" in kwargs
        or "model_type" in kwargs
    ):
        return None
    selection = get_config_selection_kwargs(kwargs)
    local = os.path.isdir(model_id_or_path)
    if gguf_file is not None:
        if local:
            root = resolve_checkpoint_subfolder(model_id_or_path, selection.get("subfolder"))
            path = source_file(root, gguf_file)
        elif os.path.isfile(model_id_or_path):
            return None
        else:
            path = _hub_config_path(os.fspath(model_id_or_path), gguf_file, selection)
            if path is None:
                return None
        return read_gguf_config(path)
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
                if snapshot.parent.name != "snapshots" or not pcre.fullmatch(r"[0-9a-f]{40}", snapshot.name):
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


def read_optional_checkpoint_metadata(model_id_or_path, filename, **kwargs):
    """Read a sidecar JSON object from the selected local or Hub checkpoint."""
    selection = get_config_selection_kwargs(kwargs)
    if os.path.isdir(model_id_or_path):
        root = resolve_checkpoint_subfolder(model_id_or_path, selection.get("subfolder"))
    elif os.path.exists(model_id_or_path):
        return None
    else:
        path = _hub_config_path(os.fspath(model_id_or_path), filename, selection)
        if path is None:
            return None
        root = path.parent
    return checkpoint_config(root, filename, optional=True)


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
