# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone MiniMax M3 text decoding and release checkpoint views."""

import torch
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, rename_checkpoint_prefixes, split_checkpoint_rows
from .decoder_variants import _partial_rotary_width
from .llama import _MLP, _Layer, _positive_float, _positive_int, _rotary, _StandaloneDecoder
from .llama_layers import GatedMLP, swiglu_oai
from .minimax_m3_attention import MiniMaxM3Cache, MiniMaxM3IndexedAttention, _MiniMaxM3Attention
from .mixtral import SparseExpertMLP, apply_experts, biased_sigmoid_route, normalize_expert_index
from .model_config import rotary_parameters
from .qwen_delta import OffsetRMSNorm


_TEXT_TYPE = "minimax_m3_vl_text"
_TEXT_ARCHITECTURE = "MiniMaxM3VLForCausalLM"


def m3_release_text_config(config):
    text = config.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") not in (None, _TEXT_TYPE):
        raise ValueError("Expected the MiniMax M3 language configuration")
    if config.get("quantization_config") is not None or text.get("quantization_config") is not None:
        raise ValueError("MiniMax M3 text extraction requires the BF16 release")
    return {**text, "model_type": _TEXT_TYPE, "architectures": [_TEXT_ARCHITECTURE]}


def m3_release_text_index(index):
    visual = ("vision_tower.", "multi_modal_projector.", "patch_merge_mlp.", "model.vision_tower.",
              "model.multi_modal_projector.", "model.patch_merge_mlp.")
    text = CheckpointIndexView({key: ref for key, ref in index.refs.items() if not key.startswith(visual)})
    return rename_checkpoint_prefixes(
        text, (("language_model.", ""), ("model.language_model.", "model.")), "MiniMax M3 text",
    )


def _layer_types(config, name, legacy, labels, default):
    count = config["num_hidden_layers"]
    types = config.get(name)
    if legacy is not None:
        if not isinstance(legacy, list) or any(type(value) is not int or value not in (0, 1) for value in legacy):
            raise ValueError(f"Invalid MiniMax M3 {name} schedule")
        mapped = [labels[value] for value in legacy]
        if types is not None and types != mapped:
            raise ValueError(f"Conflicting MiniMax M3 {name} schedule")
        types = mapped
    if types is None:
        types = [default] * count
    if not isinstance(types, list) or len(types) != count or any(kind not in labels for kind in types):
        raise ValueError(f"Expected a MiniMax M3 {name} entry for each layer")
    return types


def _text_settings(config):
    config = {
        "head_dim": 128, "num_attention_heads": 64, "num_key_value_heads": 4,
        "num_local_experts": 128, "num_experts_per_tok": 4, "rope_theta": 5e6, "rms_norm_eps": 1e-6,
        "dense_intermediate_size": 12288, "shared_intermediate_size": 3072, "swiglu_alpha": 1.702,
        "swiglu_limit": 7.0, "routed_scaling_factor": 2.0, **config,
    }
    sparse = config.get("sparse_attention_config") or {}
    if (
        not isinstance(sparse, dict) or sparse.get("sparse_score_type", "max") != "max"
        or sparse.get("sparse_init_block", 0) != 0 or config.get("sliding_window") is not None
        or config.get("use_gemma_norm", True) is not True or config.get("use_qk_norm", True) is not True
        or config.get("qk_norm_type", "per_head") != "per_head" or config.get("attention_output_gate", False)
        or config.get("scoring_func", "sigmoid") != "sigmoid" or config.get("use_routing_bias", True) is not True
        or config.get("n_shared_experts", 1) != 1 or config.get("attention_bias") or config.get("mlp_bias")
        or config.get("hidden_act", "silu") not in ("silu", "swigluoai")
    ):
        raise ValueError("Unsupported MiniMax M3 text architecture")
    schedule = sparse.get("sparse_attention_freq")
    config["layer_types"] = _layer_types(
        config, "layer_types", schedule, ("full_attention", "indexed_attention"), "full_attention",
    )
    config["mlp_layer_types"] = _layer_types(
        config, "mlp_layer_types", config.get("moe_layer_freq"), ("dense", "sparse"), "sparse",
    )
    if "indexed_attention" in config["layer_types"] and (
        sparse.get("use_sparse_attention", True) is not True or sparse.get("sparse_disable_index_value", schedule) != schedule
    ):
        raise ValueError("MiniMax M3 supports sparse index selection without index-value attention")
    for field, legacy, default in (
        ("index_n_heads", "sparse_num_index_heads", config["num_key_value_heads"]),
        ("index_head_dim", "sparse_index_dim", 128),
        ("index_block_size", "sparse_block_size", 128),
        ("index_topk_blocks", "sparse_topk_blocks", 16),
        ("index_local_blocks", "sparse_local_block", 1),
    ):
        value = config.get(field, sparse.get(legacy, default))
        if sparse.get(legacy, value) != value:
            raise ValueError(f"Conflicting MiniMax M3 indexer field {field}")
        config[field] = _positive_int(value, field)
    if "indexed_attention" in config["layer_types"] and (
        config["index_n_heads"] != config["num_key_value_heads"]
        or config["index_local_blocks"] > config["index_topk_blocks"]
    ):
        raise ValueError("MiniMax M3 requires one index head per KV group and room for its local blocks")
    for key in ("dense_intermediate_size", "shared_intermediate_size", "num_local_experts", "num_experts_per_tok"):
        _positive_int(config[key], key)
    for key in ("swiglu_alpha", "swiglu_limit", "routed_scaling_factor"):
        _positive_float(config[key], key)
    if config["num_experts_per_tok"] > config["num_local_experts"]:
        raise ValueError("MiniMax M3 selects more experts than are available")
    if config.get("architectures") == ["MiniMaxM3SparseForCausalLM"]:
        config["architectures"] = [_TEXT_ARCHITECTURE]
    return config


class _MLPWithSwiGLU(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.alpha = config["swiglu_alpha"]
        self.limit = config["swiglu_limit"]

    def forward(self, x, activation=None):
        if activation is not None:
            return GatedMLP.forward(self, x, activation)
        return self.down_proj(swiglu_oai(self.gate_proj(x), self.up_proj(x), self.alpha, self.limit))


class _Experts(SparseExpertMLP):
    expert_class = _MLPWithSwiGLU

    def __init__(self, config, group):
        super().__init__(config, group)
        self.gate.register_buffer("e_score_correction_bias", self.gate.weight.new_zeros(config["num_local_experts"]))
        self.shared_experts = _MLPWithSwiGLU({**config, "intermediate_size": config["shared_intermediate_size"]}, group)
        self.scaling = config["routed_scaling_factor"]

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        with torch.autocast(tokens.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.gate.weight)
        weights, experts = biased_sigmoid_route(logits, self.gate.e_score_correction_bias, self.top_k)
        routed = apply_experts(tokens, self.experts, experts, weights)
        return (self.shared_experts(tokens) + self.scaling * routed).reshape_as(hidden)


class _TextLayer(_Layer):
    norm_class = OffsetRMSNorm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        indexed = config["layer_types"][index] == "indexed_attention"
        self.attention_class = MiniMaxM3IndexedAttention if indexed else _MiniMaxM3Attention
        if config["mlp_layer_types"][index] == "sparse":
            self.mlp_class = _Experts
        else:
            self.mlp_class = _MLPWithSwiGLU
            config = {**config, "intermediate_size": config["dense_intermediate_size"]}
        super().__init__(config, index, heads, kv_heads, head_dim, group)


class StandaloneMiniMaxM3Text(_StandaloneDecoder):
    """Packed MiniMax M3 text model with full and block-sparse layers."""

    family = _TEXT_TYPE
    norm_class = OffsetRMSNorm
    layer_class = _TextLayer
    cache_class = MiniMaxM3Cache

    def __init__(self, config):
        config = _text_settings(config)
        head_dim = _positive_int(config["head_dim"], "head_dim")
        rope = rotary_parameters(config)
        if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("Expected default MiniMax M3 rotary frequencies")
        rope = dict(rope)
        declared = config.get("rotary_dim")
        if declared is not None:
            factor = _positive_int(declared, "rotary_dim") / head_dim
            if rope.setdefault("partial_rotary_factor", factor) != factor:
                raise ValueError("Conflicting MiniMax M3 rotary dimensions")
        config["rope_parameters"] = rope
        self.rotary_width = _partial_rotary_width(config, head_dim, 0.5)
        if "indexed_attention" in config["layer_types"] and self.rotary_width > config["index_head_dim"]:
            raise ValueError("MiniMax M3 rotary width exceeds the index head")
        self.keep_in_fp32 = ("e_score_correction_bias",) + tuple(
            f"model.layers.{i}.mlp.gate.weight" for i, kind in enumerate(config["mlp_layer_types"]) if kind == "sparse"
        )
        super().__init__(config)

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)

    def normalize_checkpoint_index(self, index):
        config = self.config
        index = normalize_expert_index(
            index, config["num_local_experts"], config["hidden_size"], config["intermediate_size"], "MiniMax M3",
        )

        def rename(key):
            return (key.replace(".self_attn.index_", ".self_attn.indexer.")
                    .replace(".mlp.e_score_correction_bias", ".mlp.gate.e_score_correction_bias"))

        refs = dict(rename_checkpoint_keys(index, rename, "MiniMax M3").refs)
        for i, kind in enumerate(config["mlp_layer_types"]):
            prefix = f"model.layers.{i}.mlp."
            if kind == "dense":
                inner = config["dense_intermediate_size"]
            else:
                prefix += "shared_experts."
                inner = config["shared_intermediate_size"]
            targets = tuple((prefix + name + ".weight", inner) for name in ("gate_proj", "up_proj"))
            split_checkpoint_rows(refs, prefix + "gate_up_proj.weight", targets, (config["hidden_size"],))
        return CheckpointIndexView(refs)
