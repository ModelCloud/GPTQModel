# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint geometry for the original experimental Qwen4 text export."""

from typing import Any


# ``Qwen/Qwen4-35B-A3B-1118 config.json`` -> ``text_config``.
QWEN4_35B_TEXT_CONFIG: dict[str, Any] = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "output_gate_type": "sigmoid",
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hc_count": 4,
    "hc_lowrank": 256,
    "ple_layer_ids": [2],
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
}

# ``INDEXER_CONFIG`` in the leaked spec.
QWEN4_35B_INDEXER_CONFIG: dict[str, Any] = {
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
}

# ``LAYER_PATTERN``: three Gated DeltaNet layers, then one QSA layer.
QWEN4_35B_LAYER_PATTERN: tuple[str, ...] = ("linear_attention",) * 3 + ("full_attention",)
QWEN4_35B_FULL_ATTENTION_INTERVAL = 4
QWEN4_35B_MAX_POSITION_EMBEDDINGS = 1_048_576
QWEN4_35B_VOCAB_SIZE = 248_320
QWEN4_35B_EOS_TOKEN_ID = 248_044
QWEN4_35B_PARTIAL_ROTARY_FACTOR = 0.25


def _text_config_of(config: Any) -> Any:
    """Return the text sub-config of a composite checkpoint, or the config."""

    if isinstance(config, dict):
        return config.get("text_config") or config
    text_config = getattr(config, "text_config", None)
    return text_config if text_config is not None else config


def is_qwen4_35b_config(config: Any) -> bool:
    """Whether ``config`` has the leaked Qwen4-35B-A3B shape.

    Only structural fields are compared; callers can use this on a composite
    ``qwen4_exp`` config (its ``text_config``) or a standalone
    ``qwen4_exp_text`` config.
    """

    text = _text_config_of(config)
    checks = {
        **QWEN4_35B_TEXT_CONFIG,
        **QWEN4_35B_INDEXER_CONFIG,
        "max_position_embeddings": QWEN4_35B_MAX_POSITION_EMBEDDINGS,
        "vocab_size": QWEN4_35B_VOCAB_SIZE,
    }
    getter = text.get if isinstance(text, dict) else lambda key: getattr(text, key, None)
    return all(getter(key) == value for key, value in checks.items())
