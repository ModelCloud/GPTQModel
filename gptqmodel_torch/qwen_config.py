# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Qwen hybrid attention configuration."""

from .model_config import _positive_float, _positive_int, rotary_parameters


QWEN_HEAD_DEFAULTS = {
    "head_dim": 256,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_conv_kernel_dim": 4,
}


def qwen_hybrid_config(config, architectures):
    config = {"attention_bias": False, "norm_topk_prob": True, "decoder_sparse_step": 1, "tie_word_embeddings": False, **config}
    family = config.get("model_type")
    if family not in architectures or config.get("architectures") not in (
        None,
        [],
        [architectures[family]],
    ):
        raise ValueError("Expected a Qwen3-Next or Qwen3.5 text causal LM")
    if config.get("hidden_act", "silu") != "silu" or config.get("mlp_bias"):
        raise ValueError("Qwen hybrid requires a bias-free SiLU feed-forward network")
    _positive_float(config.setdefault("rms_norm_eps", 1e-6), "rms_norm_eps")
    for name in ("vocab_size", "hidden_size", "num_attention_heads", "num_key_value_heads"):
        _positive_int(config.get(name), name)
    for name, default in QWEN_HEAD_DEFAULTS.items():
        _positive_int(config.setdefault(name, default), name)
    if (
        config["linear_num_value_heads"] % config["linear_num_key_heads"]
        or config["num_attention_heads"] % config["num_key_value_heads"]
    ):
        raise ValueError("Qwen hybrid requires integral grouped query and delta head ratios")
    count = _positive_int(config["num_hidden_layers"], "num_hidden_layers")
    if config.get("layer_types") is None:
        interval = _positive_int(config.get("full_attention_interval", 4), "full_attention_interval")
        config["layer_types"] = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(count)
        ]
    if len(config["layer_types"]) != count or set(config["layer_types"]) - {"full_attention", "linear_attention"}:
        raise ValueError("Expected a full/linear attention type for every Qwen hybrid layer")
    config.setdefault("num_experts", {"qwen3_next": 512, "qwen3_5_text": 0, "qwen3_5_moe_text": 256}[family])
    if type(config["num_experts"]) is not int or config["num_experts"] < 0:
        raise ValueError("num_experts must be a nonnegative integer")
    if family == "qwen3_5_text" and config["num_experts"]:
        raise ValueError("Expected a dense Qwen3.5 text config")
    if config["num_experts"]:
        config.setdefault("moe_intermediate_size", 512)
        config.setdefault("shared_expert_intermediate_size", 512)
        k = _positive_int(
            config.setdefault("num_experts_per_tok", 10 if family == "qwen3_next" else 8), "num_experts_per_tok"
        )
        if k > config["num_experts"]:
            raise ValueError("num_experts_per_tok exceeds num_experts")
    if type(config["norm_topk_prob"]) is not bool:
        raise ValueError("norm_topk_prob must be a boolean")
    if config.get("mlp_only_layers") is None:
        config["mlp_only_layers"] = []
    if not isinstance(config["mlp_only_layers"], list) or any(
        type(i) is not int or not 0 <= i < count for i in config["mlp_only_layers"]
    ):
        raise ValueError("mlp_only_layers must contain valid layer indices")
    _positive_int(config["decoder_sparse_step"], "decoder_sparse_step")
    rope = rotary_parameters(config)
    if rope.get("rope_type", rope.get("type", "default")) != "default":
        raise ValueError("Qwen hybrid supports default partial rotary embeddings")
    rotary_dim = int(
        config["head_dim"] * rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 0.25))
    )
    if not 0 < rotary_dim <= config["head_dim"] or rotary_dim % 2:
        raise ValueError("Expected a positive even partial rotary width")
    theta = _positive_float(rope.get("rope_theta", config.get("rope_theta", 10000)), "rope_theta")
    sections = rope.get("mrope_section", [24, 20, 20])
    if (
        not isinstance(sections, (list, tuple))
        or len(sections) != 3
        or any(type(n) is not int or n < 0 for n in sections)
    ):
        raise ValueError("mrope_section must contain three nonnegative integer widths")
    return config, rotary_dim, sections, theta
