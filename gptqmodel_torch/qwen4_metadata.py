# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint geometry for the original experimental Qwen4 text export."""

from typing import Any

from .dimensions import checkpoint_dimensions
from .model_config import _positive_float, _positive_int
from .qwen_config import QWEN_HEAD_DEFAULTS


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
    if isinstance(text, dict):
        text = checkpoint_dimensions(text)
    checks = {
        **QWEN4_35B_TEXT_CONFIG,
        **QWEN4_35B_INDEXER_CONFIG,
        "max_position_embeddings": QWEN4_35B_MAX_POSITION_EMBEDDINGS,
        "vocab_size": QWEN4_35B_VOCAB_SIZE,
    }
    getter = text.get if isinstance(text, dict) else lambda key: getattr(text, key, None)
    return all(getter(key) == value for key, value in checks.items())


_MOE_ARCHITECTURES = {"qwen4_exp_text": "Qwen4ExpForCausalLM", "qwen4_moe_text": "Qwen4MoeForCausalLM"}
QWEN4_TEXT_TYPES = {
    "qwen4": "qwen4_text",
    "qwen4_dense": "qwen4_text",
    "qwen4dense": "qwen4_text",
    "qwen4_exp": "qwen4_exp_text",
    "qwen4_moe": "qwen4_moe_text",
    "qwen4moe": "qwen4_moe_text",
}


def qwen4_text_only(config):
    family = QWEN4_TEXT_TYPES.get(config.get("model_type"))
    return family is not None and (
        config.get("language_model_only") is True
        or (family == "qwen4_exp_text" and is_qwen4_35b_config(config))
        or config.get("architectures") == [_MOE_ARCHITECTURES.get(family, "Qwen4ForCausalLM")]
    )


def normalize_qwen4_text_config(config):
    config = dict(config)
    family = config.get("model_type")
    architectures = config.get("architectures")
    if qwen4_text_only(config):
        family = QWEN4_TEXT_TYPES[family]
        causal = _MOE_ARCHITECTURES.get(family, "Qwen4ForCausalLM")
        if architectures == [causal.removesuffix("ForCausalLM") + "ForConditionalGeneration"]:
            # A text-only export can retain the composite head name.
            architectures = [causal]
        text = config.pop("text_config", None)
        if text is not None:
            accepted = (None, family, "qwen4_dense_text") if family == "qwen4_text" else (None, family)
            if not isinstance(text, dict) or text.get("model_type") not in accepted:
                raise ValueError("Unexpected Qwen4 text architecture")
            config = {
                **config,
                **text,
                "quantization_config": config.get("quantization_config"),
            }
        config["model_type"] = family
        config["architectures"] = architectures
    routed = family in _MOE_ARCHITECTURES
    architecture = _MOE_ARCHITECTURES.get(family, "Qwen4ForCausalLM")
    if family not in {"qwen4_text", "qwen4_dense_text", *_MOE_ARCHITECTURES} or architectures not in (
        None,
        [],
        [architecture],
    ):
        raise ValueError("Expected a Qwen4 text causal LM")
    if routed:
        for key in (
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        ):
            _positive_int(config.get(key), key)
        if config["num_experts_per_tok"] > config["num_experts"]:
            raise ValueError("num_experts_per_tok exceeds num_experts")
        if not config.get("indexer_n_heads"):
            raise ValueError("Qwen4 routed text requires indexed attention")
        if config.get("engram_bits") is not None:
            raise ValueError("Expected floating-point Qwen4 PLE embeddings")
        if config.get("ple_layer_ids"):
            for key in (
                "split_ngram_parts",
                "ple_embed_dim",
                "ngram_size",
                "heads_per_ngram",
                "make_ngram_vocab_size_divisible_by",
                "ngram_vocab_size_base",
                "ple_conv_kernel_size",
            ):
                _positive_int(config.get(key), key)
            if config["ngram_size"] < 2 or config["ple_embed_dim"] % (
                (config["ngram_size"] - 1) * config["heads_per_ngram"]
            ):
                raise ValueError("Invalid Qwen4 PLE embedding dimensions")
        config.setdefault("seed", 1234)
    elif config.get("num_experts") or config.get("ple_layer_ids"):
        raise ValueError("Qwen4 dense text requires a dense feed-forward network without PLE")
    config.setdefault("hidden_act", "silu")
    if config["hidden_act"] != "silu" or config.get("output_gate_type") not in (None, "sigmoid", "silu"):
        raise ValueError("Unsupported Qwen4 activation")
    config["output_gate_type"] = config.get("output_gate_type") or config["hidden_act"]
    defaults = {
        **QWEN_HEAD_DEFAULTS,
        "indexer_n_heads": 16,
        "indexer_head_dim": 256,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "hc_count": 4,
        "hc_lowrank": 320,
    }
    for name, default in defaults.items():
        _positive_int(config.setdefault(name, default), name)
    for name in (
        "vocab",
        "hidden_size",
        "layers_hidden",
        "num_attention_heads",
        "num_key_value_heads",
    ):
        _positive_int(config.get(name), name)
    if not routed:
        _positive_int(config.get("intermediate_size"), "intermediate_size")
    _positive_float(config.setdefault("rms_norm_eps", 1e-6), "rms_norm_eps")
    if (
        config.get("indexer_kv_heads", 1) != 1
        or config["num_attention_heads"] % config["num_key_value_heads"]
        or config["linear_num_value_heads"] % config["linear_num_key_heads"]
    ):
        raise ValueError("Invalid Qwen4 attention head counts")
    if config["hc_count"] < 2:
        raise ValueError("Qwen4 requires at least two residual streams")
    if config["indexer_budget"] % config["indexer_compress_ratio"]:
        raise ValueError("Qwen4 indexer budget must contain whole compression groups")
    count = config["layers_hidden"]
    if config.get("layer_types") is None:
        interval = _positive_int(config.get("full_attention_interval", 4), "full_attention_interval")
        config["layer_types"] = [
            "indexed_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(count)
        ]
    if len(config["layer_types"]) != count or set(config["layer_types"]) - {
        "indexed_attention",
        "full_attention",
        "linear_attention",
    }:
        raise ValueError("Expected one indexed or linear attention type per layer")
    rope = config.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError("Expected default Qwen4 rotary embedding")
    rotary_dim = int(
        config["head_dim"] * rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 0.25))
    )
    if rotary_dim % 2 or not 0 < rotary_dim <= min(config["head_dim"], config["indexer_head_dim"]):
        raise ValueError("Invalid Qwen4 indexed rotary dimension")
    sections = rope.get("mrope_section", [24, 20, 20])
    theta = _positive_float(rope.get("rope_theta", config.get("rope_theta", 10000)), "rope_theta")
    ple_layers = config.get("ple_layer_ids") or []
    if any(
        type(i) is not int or not 1 <= i <= count or config["layer_types"][i - 1] != "linear_attention"
        for i in ple_layers
    ) or len(set(ple_layers)) != len(ple_layers):
        raise ValueError("Qwen4 PLE requires distinct one-based linear-attention layer indices")

    config["layer_types"] = ["indexed_attention" if kind == "full_attention" else kind for kind in config["layer_types"]]
    config["ple_layer_ids"] = ple_layers
    config.setdefault("attention_bias", False)
    config.setdefault("norm_topk_prob", True)
    config.setdefault("tie_word_embeddings", False)
    return config, rotary_dim, sections, theta
