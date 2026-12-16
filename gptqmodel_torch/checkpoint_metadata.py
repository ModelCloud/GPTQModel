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

_T5_GGUF_CONFIG_FIELDS = {
    "context_length": "n_positions",
    "block_count": "num_layers",
    "feed_forward_length": "d_ff",
    "embedding_length": "d_model",
    "attention.key_length": "d_kv",
    "attention.head_count": "num_heads",
    "attention.head_count_kv": "num_key_value_heads",
    "attention.layer_norm_epsilon": "layer_norm_epsilon",
    "attention.relative_buckets_count": "relative_attention_num_buckets",
    "decoder_start_token_id": "decoder_start_token_id",
    "vocab_size": "vocab_size",
}

_QWEN2_MOE_GGUF_CONFIG_FIELDS = _GGUF_COMMON_FIELDS | {
    "rope.freq_base": "rope_theta",
    "expert_count": "num_experts",
    "expert_used_count": "num_experts_per_tok",
}

_QWEN3_MOE_GGUF_CONFIG_FIELDS = _GGUF_COMMON_FIELDS | {
    "attention.key_length": "head_dim",
    "rope.freq_base": "rope_theta",
    "expert_count": "num_experts",
    "expert_used_count": "num_experts_per_tok",
}

_GPT_OSS_GGUF_CONFIG_FIELDS = _GGUF_COMMON_FIELDS | {
    "rope.freq_base": "rope_theta",
    "expert_count": "num_local_experts",
    "expert_used_count": "num_experts_per_tok",
    "sliding_window": "sliding_window",
}

_MINIMAX_M2_GGUF_CONFIG_FIELDS = {
    "context_length": "max_position_embeddings",
    "block_count": "num_hidden_layers",
    "feed_forward_length": "intermediate_size",
    "embedding_length": "hidden_size",
    "rope.dimension_count": "rotary_dim",
    "rope.freq_base": "rope_theta",
    "attention.head_count": "num_attention_heads",
    "attention.head_count_kv": "num_key_value_heads",
    "attention.key_length": "head_dim",
    "attention.layer_norm_rms_epsilon": "rms_norm_eps",
    "expert_count": "num_local_experts",
    "expert_used_count": "num_experts_per_tok",
    "vocab_size": "vocab_size",
    "expert_gating_func": "scoring_func",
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
    "bloom": {
        "block_count": "n_layer",
        "embedding_length": "hidden_size",
        "attention.head_count": "n_head",
        "attention.layer_norm_epsilon": "layer_norm_epsilon",
        "vocab_size": "vocab_size",
    },
    "falcon": {
        "context_length": "max_position_embeddings",
        "block_count": "num_hidden_layers",
        "feed_forward_length": "ffn_hidden_size",
        "embedding_length": "hidden_size",
        "rope.freq_base": "rope_theta",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_kv_heads",
        "attention.layer_norm_rms_epsilon": "layer_norm_epsilon",
        "vocab_size": "vocab_size",
    },
    "stablelm": {
        "context_length": "max_position_embeddings",
        "block_count": "num_hidden_layers",
        "feed_forward_length": "intermediate_size",
        "embedding_length": "hidden_size",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads",
        "attention.layer_norm_epsilon": "layer_norm_eps",
        "vocab_size": "vocab_size",
    },
    "starcoder2": {
        "context_length": "max_position_embeddings",
        "block_count": "num_hidden_layers",
        "feed_forward_length": "intermediate_size",
        "embedding_length": "hidden_size",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads",
        "attention.layer_norm_epsilon": "norm_epsilon",
        "vocab_size": "vocab_size",
    },
    "qwen2_moe": _QWEN2_MOE_GGUF_CONFIG_FIELDS,
    "qwen2moe": _QWEN2_MOE_GGUF_CONFIG_FIELDS,
    "qwen3_moe": _QWEN3_MOE_GGUF_CONFIG_FIELDS,
    "qwen3moe": _QWEN3_MOE_GGUF_CONFIG_FIELDS,
    "gpt_oss": _GPT_OSS_GGUF_CONFIG_FIELDS,
    "gpt-oss": _GPT_OSS_GGUF_CONFIG_FIELDS,
    "mamba": {
        "vocab_size": "vocab_size",
        "context_length": "max_position_embeddings",
        "embedding_length": "hidden_size",
        "attention.layer_norm_rms_epsilon": "layer_norm_epsilon",
        "block_count": "num_hidden_layers",
        "ssm.conv_kernel": "conv_kernel",
        "ssm.state_size": "state_size",
        "ssm.time_step_rank": "time_step_rank",
        "ssm.inner_size": "intermediate_size",
    },
    "nemotron": {
        "context_length": "max_position_embeddings",
        "block_count": "num_hidden_layers",
        "feed_forward_length": "intermediate_size",
        "embedding_length": "hidden_size",
        "rope.freq_base": "rope_theta",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads",
        "attention.layer_norm_rms_epsilon": "norm_eps",
        "vocab_size": "vocab_size",
    },
    "deci": _GGUF_COMMON_FIELDS | {"rope.freq_base": "rope_theta"},
    "gemma4": {
        "context_length": "max_position_embeddings",
        "block_count": "num_hidden_layers",
        "feed_forward_length": "intermediate_size",
        "embedding_length": "hidden_size",
        "attention.key_length": "global_head_dim",
        "attention.head_count": "num_attention_heads",
        "attention.head_count_kv": "num_key_value_heads",
        "attention.layer_norm_rms_epsilon": "rms_norm_eps",
        "attention.sliding_window": "sliding_window",
        "vocab_size": "vocab_size",
    },
    "t5": _T5_GGUF_CONFIG_FIELDS,
    "umt5": _T5_GGUF_CONFIG_FIELDS,
    "t5encoder": _T5_GGUF_CONFIG_FIELDS,
    "minimax_m2": _MINIMAX_M2_GGUF_CONFIG_FIELDS,
    "minimax-m2": _MINIMAX_M2_GGUF_CONFIG_FIELDS,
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


_GGUF_QWEN35_FIELDS = (
    "attention.key_length",
    "ssm.time_step_rank",
    "nextn_predict_layers",
    "context_length",
    "embedding_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.layer_norm_rms_epsilon",
    "full_attention_interval",
    "ssm.conv_kernel",
    "ssm.state_size",
    "ssm.group_count",
    "block_count",
    "ssm.inner_size",
    "rope.freq_base",
    "rope.dimension_sections",
    "rope.dimension_count",
    "feed_forward_length",
)
_GGUF_FAST_CONFIG_FIELDS = {
    "qwen35": _GGUF_QWEN35_FIELDS,
    "qwen35moe": _GGUF_QWEN35_FIELDS
    + (
        "expert_feed_forward_length",
        "expert_shared_feed_forward_length",
        "expert_count",
        "expert_used_count",
    ),
    "lfm2": (
        "context_length",
        "embedding_length",
        "feed_forward_length",
        "block_count",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.layer_norm_rms_epsilon",
        "shortconv.l_cache",
        "rope.freq_base",
    ),
}


def _qwen35_config(metadata, tensor_names, prefix="qwen35"):
    def key(name):
        return metadata[f"{prefix}.{name}"]

    head_dim = key("attention.key_length")
    value_heads = key("ssm.time_step_rank")
    mtp_layers = metadata.get(f"{prefix}.nextn_predict_layers", 0)
    config = {
        "model_type": "qwen3_5_text",
        "architectures": ["Qwen3_5ForCausalLM"],
        "max_position_embeddings": key("context_length"),
        "hidden_size": key("embedding_length"),
        "num_attention_heads": key("attention.head_count"),
        "num_key_value_heads": key("attention.head_count_kv"),
        "head_dim": head_dim,
        "rms_norm_eps": key("attention.layer_norm_rms_epsilon"),
        "full_attention_interval": key("full_attention_interval"),
        "linear_conv_kernel_dim": key("ssm.conv_kernel"),
        "linear_key_head_dim": key("ssm.state_size"),
        "linear_num_key_heads": key("ssm.group_count"),
        "linear_num_value_heads": value_heads,
        "num_hidden_layers": key("block_count") - mtp_layers,
        "linear_value_head_dim": key("ssm.inner_size") // value_heads,
        "rope_parameters": {
            "rope_theta": key("rope.freq_base"),
            "mrope_section": [section for section in key("rope.dimension_sections") if section],
            "mrope_interleaved": True,
            "partial_rotary_factor": key("rope.dimension_count") / head_dim,
        },
        "vocab_size": metadata["tokenizer.ggml.tokens"],
        "tie_word_embeddings": "output.weight" not in tensor_names,
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }
    if (feed_forward := metadata.get(f"{prefix}.feed_forward_length")) is not None:
        config["intermediate_size"] = feed_forward
    return config


def _qwen35moe_config(metadata, tensor_names):
    config = _qwen35_config(metadata, tensor_names, prefix="qwen35moe")

    def key(name):
        return metadata[f"qwen35moe.{name}"]

    return config | {
        "model_type": "qwen3_5_moe_text",
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "moe_intermediate_size": key("expert_feed_forward_length"),
        "shared_expert_intermediate_size": key("expert_shared_feed_forward_length"),
        "num_experts": key("expert_count"),
        "num_experts_per_tok": key("expert_used_count"),
    }


def _lfm2_config(metadata, tensor_names):
    def key(name):
        return metadata[f"lfm2.{name}"]

    kv_heads_per_layer = key("attention.head_count_kv")
    return {
        "model_type": "lfm2",
        "architectures": ["Lfm2ForCausalLM"],
        "max_position_embeddings": key("context_length"),
        "hidden_size": key("embedding_length"),
        "intermediate_size": key("feed_forward_length"),
        "block_auto_adjust_ff_dim": False,
        "num_hidden_layers": key("block_count"),
        "num_attention_heads": key("attention.head_count"),
        "num_key_value_heads": max(kv_heads_per_layer),
        "layer_types": ["full_attention" if heads else "conv" for heads in kv_heads_per_layer],
        "norm_eps": key("attention.layer_norm_rms_epsilon"),
        "conv_L_cache": key("shortconv.l_cache"),
        "conv_bias": any(name.startswith("blk.") and name.endswith("shortconv.in_proj.bias") for name in tensor_names),
        "rope_parameters": {"rope_type": "default", "rope_theta": key("rope.freq_base")},
        "vocab_size": metadata["tokenizer.ggml.tokens"],
        "tie_word_embeddings": "output.weight" not in tensor_names,
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id"),
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id"),
        "pad_token_id": metadata.get("tokenizer.ggml.padding_token_id"),
    }


_GGUF_FAST_CONFIG_BUILDERS = {
    "qwen35": _qwen35_config,
    "qwen35moe": _qwen35moe_config,
    "lfm2": _lfm2_config,
}

_GGUF_ARCHITECTURE_MODEL_TYPES = {
    "qwen2moe": "qwen2_moe",
    "qwen3moe": "qwen3_moe",
    "gpt-oss": "gpt_oss",
    "minimax-m2": "minimax_m2",
}

_GPT_OSS_ROPE_SCALING_FIELDS = (
    "type",
    "factor",
    "alpha",
    "attn_factor",
    "attention_factor",
    "original_context_length",
    "original_max_position_embeddings",
    "finetuned",
    "yarn_log_multiplier",
    "yarn_ext_factor",
    "yarn_attn_factor",
    "yarn_beta_fast",
    "yarn_beta_slow",
    "beta_fast",
    "beta_slow",
)


def _gpt_oss_rope_scaling(metadata):
    rope_type = metadata.get("gpt-oss.rope.scaling.type")
    if rope_type is None:
        return None
    rope_scaling = {"rope_type": rope_type}
    prefix = "gpt-oss.rope.scaling."
    for key, value in metadata.items():
        if not key.startswith(prefix):
            continue
        suffix = key[len(prefix):]
        if suffix == "type":
            continue
        if suffix in ("factor", "attention_factor", "beta_fast", "beta_slow"):
            value = float(value)
        elif suffix in ("original_context_length", "original_max_position_embeddings"):
            suffix = "original_max_position_embeddings"
            value = int(value)
        rope_scaling[suffix] = value
    return rope_scaling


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
        "tokenizer.ggml.tokens",
    }
    for architecture, mapping in _GGUF_CONFIG_FIELDS.items():
        wanted_fields.update(f"{architecture}.{source}" for source in mapping)
    for architecture, fields in _GGUF_FAST_CONFIG_FIELDS.items():
        wanted_fields.update(f"{architecture}.{field}" for field in fields)
    wanted_fields.update(
        f"gpt-oss.rope.scaling.{field}" for field in _GPT_OSS_ROPE_SCALING_FIELDS
    )
    metadata, tensors = read_gguf_metadata(
        path,
        wanted_fields=wanted_fields,
        counted_arrays={"tokenizer.ggml.tokens"},
    )
    architecture = metadata.get("general.architecture")
    if architecture is None:
        raise ValueError("GGUF metadata has no `general.architecture` field.")
    builder = _GGUF_FAST_CONFIG_BUILDERS.get(architecture)
    if builder is not None:
        return builder(metadata, tuple(tensors))
    fields = _GGUF_CONFIG_FIELDS.get(architecture)
    if fields is None:
        raise ValueError(f"GGUF model with architecture {architecture} is not supported yet.")

    model_type = _GGUF_ARCHITECTURE_MODEL_TYPES.get(architecture, architecture)
    if architecture == "llama" and "mistral" in str(metadata.get("general.name", "")).lower():
        model_type = "mistral"
    elif architecture == "gemma3":
        model_type = "gemma3_text"
    elif architecture == "gemma4":
        model_type = "gemma4_text"
    elif "t5" in architecture:
        model_type = "umt5" if "umt5" in str(metadata.get("general.name", "")).lower() else "t5"
    payload = {"model_type": model_type}
    if architecture in ("gemma3", "gemma4"):
        prefixes = (architecture,)
    elif model_type != architecture:
        prefixes = (architecture, model_type)
    else:
        prefixes = (architecture,)
    for source, target in fields.items():
        for prefix in prefixes:
            key = f"{prefix}.{source}"
            if key in metadata:
                value = metadata[key]
                break
        else:
            continue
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

    if "vocab_size" not in payload:
        if "token_embd.weight" in tensors:
            payload["vocab_size"] = max(tensors["token_embd.weight"])
        elif "tokenizer.ggml.tokens" in metadata:
            payload["vocab_size"] = metadata["tokenizer.ggml.tokens"]
    if architecture == "falcon":
        payload["bias"] = any(
            name.endswith((".attn_qkv.bias", ".attn_output.bias", ".ffn_up.bias", ".ffn_down.bias"))
            for name in tensors
        )
        payload["new_decoder_architecture"] = any(
            name.endswith((".attn_norm_2.weight", ".attn_norm_2.bias")) for name in tensors
        )
        num_kv_heads = payload.get("num_kv_heads")
        if num_kv_heads is not None and not payload["new_decoder_architecture"]:
            payload["multi_query"] = num_kv_heads == 1
    if architecture == "stablelm":
        payload["use_qkv_bias"] = any(
            name.endswith(("attn_q.bias", "attn_k.bias", "attn_v.bias")) for name in tensors
        )
        payload["use_parallel_residual"] = not any(".ffn_norm." in name for name in tensors)
    if architecture == "starcoder2":
        payload["use_bias"] = any(name.endswith(".attn_q.bias") for name in tensors)
    if model_type == "qwen3_moe":
        payload.setdefault("norm_topk_prob", True)
    if model_type == "minimax_m2":
        payload.setdefault("use_routing_bias", True)
        scoring_func = payload.get("scoring_func")
        if isinstance(scoring_func, int):
            payload["scoring_func"] = {0: "none", 1: "softmax", 2: "sigmoid"}.get(
                scoring_func, "softmax"
            )
    if model_type == "gemma4_text":
        payload["eos_token_id"] = [1, 106, 50]
    if "t5" in architecture:
        payload["is_gated_act"] = True
        if "t5encoder" in architecture:
            payload["architectures"] = [
                "UMT5EncoderModel" if model_type == "umt5" else "T5EncoderModel"
            ]
    if model_type == "gpt_oss":
        rope_scaling = _gpt_oss_rope_scaling(metadata)
        if rope_scaling is not None:
            payload["rope_scaling"] = rope_scaling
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
