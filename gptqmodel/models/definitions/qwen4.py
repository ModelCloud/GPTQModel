# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Qwen4 support for the Qwen4-Exp architecture.

Qwen4-35B-A3B is the checkpoint described by the withdrawn AMD/SGLang pull
request (sgl-project/sgl-amd-mono#227, commit 2a72a84). The checkpoint keeps
the Qwen4-Exp network and its ``qwen4_exp`` / ``qwen4_exp_text`` model types;
``qwen4``, ``qwen4_text``, ``qwen4_moe`` and ``qwen4_dense`` are accepted as
convenience aliases. The constants below are the leaked
``Qwen/Qwen4-35B-A3B-1118`` ``text_config`` values, not guesses:

* hidden 2,048, 40 layers, 16 Q heads / 2 KV heads, head_dim 256
* 3 Gated DeltaNet layers then 1 Qwen Sparse Attention layer, repeated 10x
* 256 routed experts, top-8, 512-wide expert and shared-expert FFNs
* one PLE layer at one-indexed layer 2 (embedding width 2,048)
* QSA indexer: 4 heads x 128, 4-token blocks, 2,048-token (512-block) budget
* 1,048,576 positions and a 248,320-row embedding table

The public Transformers port implements the sparse-MoE decoder only. Dense
Qwen4 sizes (4B / 27B) are therefore not registered here until the port gains
the dense FFN branch.
"""

from __future__ import annotations

from typing import Any

from ..fusable import FusableConfig, LlamaFusableConfig
from .qwen4_exp import Qwen4ExpQModel, Qwen4ExpTextQModel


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


def qwen4_35b_text_config(**overrides: Any):
    """Build the leaked Qwen4-35B-A3B text config.

    No checkpoint is required. ``overrides`` is useful for tiny synthetic
    models that keep the leaked topology (layer pattern, PLE placement, QSA
    budget, expert routing) at a smaller width.
    """

    from ..ports.native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    kwargs = dict(QWEN4_35B_TEXT_CONFIG)
    kwargs.update(QWEN4_35B_INDEXER_CONFIG)
    kwargs["rope_parameters"] = {
        "partial_rotary_factor": QWEN4_35B_PARTIAL_ROTARY_FACTOR,
        "rope_type": "default",
    }
    kwargs["vocab_size"] = QWEN4_35B_VOCAB_SIZE
    kwargs["max_position_embeddings"] = QWEN4_35B_MAX_POSITION_EMBEDDINGS
    kwargs["eos_token_id"] = QWEN4_35B_EOS_TOKEN_ID
    kwargs["bos_token_id"] = 1
    kwargs["pad_token_id"] = 0
    kwargs.update(overrides)
    interval = int(kwargs.pop("full_attention_interval", QWEN4_35B_FULL_ATTENTION_INTERVAL))
    if "layer_types" not in overrides:
        num_hidden_layers = int(kwargs["num_hidden_layers"])
        if interval < 1:
            raise ValueError(f"full_attention_interval must be positive, got {interval}")
        if num_hidden_layers % interval:
            raise ValueError(
                f"num_hidden_layers ({num_hidden_layers}) must be divisible by full_attention_interval ({interval})"
            )
        kwargs["full_attention_interval"] = interval
    return Qwen4ExpTextConfig(**kwargs)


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


def is_qwen4_text_only_config(config: Any) -> bool:
    """Whether a Qwen4 checkpoint should be loaded as a text-only causal LM.

    Qwen4-35B-A3B nests its decoder under ``text_config`` while shipping no
    vision tower. The checkpoint's declared architecture is the reliable
    signal; a missing architecture falls back to the model type.
    """

    # Qwen4-35B-A3B is a text checkpoint even when the family config declares
    # the composite generation class (the leaked SGLang fixture does). The
    # exact leaked shape is the strongest signal, so check it before the
    # architecture hint.
    if is_qwen4_35b_config(config):
        return True

    architectures = getattr(config, "architectures", None) or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    names = {str(name) for name in architectures}
    if any(name.endswith("ForCausalLM") for name in names):
        return True
    if any("ConditionalGeneration" in name for name in names):
        return False

    model_type = str(getattr(config, "model_type", "") or "").lower()
    return model_type in {
        "qwen4",
        "qwen4_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen4_dense",
        "qwen4_dense_text",
        "qwen4moe",
        "qwen4dense",
        "qwen4_exp_text",
    }


class Qwen4QModel(Qwen4ExpQModel):
    """Qwen4 composite / multimodal checkpoints (Qwen4-Exp layout)."""

    fusable = FusableConfig(("qwen4", "qwen4_exp")).merge(
        LlamaFusableConfig(),
        profiles=("qkv",),
    )


class Qwen4TextQModel(Qwen4ExpTextQModel):
    """Qwen4 text-only checkpoints, including Qwen4-35B-A3B."""

    fusable = FusableConfig(
        (
            "qwen4_text",
            "qwen4_moe",
            "qwen4_moe_text",
            "qwen4_dense",
            "qwen4_dense_text",
            "qwen4moe",
            "qwen4dense",
            "qwen4_exp_text",
        )
    ).merge(LlamaFusableConfig(), profiles=("qkv",))


# Descriptive aliases for callers that spell the model size out.
QWEN4_35B_A3B_TEXT_CONFIG = QWEN4_35B_TEXT_CONFIG
QWEN4_35B_A3B_INDEXER_CONFIG = QWEN4_35B_INDEXER_CONFIG
QWEN4_35B_A3B_LAYER_PATTERN = QWEN4_35B_LAYER_PATTERN
qwen4_35b_a3b_text_config = qwen4_35b_text_config
is_qwen4_35b_a3b_config = is_qwen4_35b_config


__all__ = [
    "QWEN4_35B_A3B_INDEXER_CONFIG",
    "QWEN4_35B_A3B_LAYER_PATTERN",
    "QWEN4_35B_A3B_TEXT_CONFIG",
    "QWEN4_35B_EOS_TOKEN_ID",
    "QWEN4_35B_FULL_ATTENTION_INTERVAL",
    "QWEN4_35B_INDEXER_CONFIG",
    "QWEN4_35B_LAYER_PATTERN",
    "QWEN4_35B_MAX_POSITION_EMBEDDINGS",
    "QWEN4_35B_TEXT_CONFIG",
    "QWEN4_35B_VOCAB_SIZE",
    "Qwen4QModel",
    "Qwen4TextQModel",
    "is_qwen4_35b_a3b_config",
    "is_qwen4_35b_config",
    "is_qwen4_text_only_config",
    "qwen4_35b_a3b_text_config",
    "qwen4_35b_text_config",
]
