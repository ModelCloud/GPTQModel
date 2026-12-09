# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Qwen3MoE with head-normalized GQA and selective dense MLP layers."""

from torch import nn

from .llama import _MLP, _Attention, _Layer, _positive_int, _RMSNorm, _rotary, _StandaloneDecoder
from .mixtral import SparseExpertMLP, normalize_expert_index


class _Qwen3MoeLayer(_Layer):
    sparse_mlp_class = SparseExpertMLP
    dense_mlp_class = _MLP

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _Attention(config, index, heads, kv_heads, head_dim, group)
        if (
            config["num_local_experts"]
            and index not in config["mlp_only_layers"]
            and (index + 1) % config["decoder_sparse_step"] == 0
        ):
            expert_config = dict(config, intermediate_size=config["moe_intermediate_size"])
            self.mlp = self.sparse_mlp_class(expert_config, group, renormalize=config["norm_topk_prob"])
        else:
            self.mlp = self.dense_mlp_class(config, group)
        width, eps = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        self.input_layernorm = _RMSNorm(width, eps)
        self.post_attention_layernorm = _RMSNorm(width, eps)


class StandaloneQwen3Moe(_StandaloneDecoder):
    family = "qwen3_moe"
    layer_class = _Qwen3MoeLayer

    def __init__(self, config):
        config = dict(config)
        count = config.setdefault("num_local_experts", config.get("num_experts", 128))
        if type(count) is not int or count < 0 or config.get("num_experts", count) != count:
            raise ValueError("Qwen3MoE expert count must be a consistent nonnegative integer")
        top_k = _positive_int(config.setdefault("num_experts_per_tok", 8), "num_experts_per_tok")
        if count and top_k > count:
            raise ValueError("num_experts_per_tok exceeds num_local_experts")
        _positive_int(config.setdefault("decoder_sparse_step", 1), "decoder_sparse_step")
        _positive_int(config.setdefault("moe_intermediate_size", 768), "moe_intermediate_size")
        if type(config.setdefault("norm_topk_prob", False)) is not bool:
            raise ValueError("norm_topk_prob must be a boolean")
        if config.get("mlp_only_layers") is None:
            config["mlp_only_layers"] = []
        dense = config["mlp_only_layers"]
        if not isinstance(dense, list) or any(
            type(i) is not int or not 0 <= i < config["num_hidden_layers"] for i in dense
        ):
            raise ValueError("mlp_only_layers must contain valid layer indices")
        if config.get("mlp_bias"):
            raise ValueError("Qwen3MoE requires bias-free MLPs")
        sliding = config.get("use_sliding_window", False)
        if type(sliding) is not bool:
            raise ValueError("use_sliding_window must be a boolean")
        config["sliding_window"] = config.get("sliding_window", 4096) if sliding else None
        config.setdefault("num_key_value_heads", 4)
        super().__init__(config)

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["num_local_experts"],
            self.config["hidden_size"],
            self.config["moe_intermediate_size"],
            self.__class__.__name__.removeprefix("Standalone"),
        )


class StandaloneMellum(StandaloneQwen3Moe):
    """Packed Mellum with separate rotary tables for full and sliding layers."""

    family = "mellum"

    def __init__(self, config):
        config = dict(config)
        layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        if config.get("layer_types") is None:
            config["layer_types"] = ["full_attention"] * layers
        mlp_types = config.get("mlp_layer_types")
        if mlp_types is None:
            mlp_types = ["sparse"] * layers
        if not isinstance(mlp_types, list) or len(mlp_types) != layers or any(
            kind not in ("dense", "sparse") for kind in mlp_types
        ):
            raise ValueError("Mellum mlp_layer_types must declare dense or sparse for each layer")
        config["mlp_only_layers"] = [index for index, kind in enumerate(mlp_types) if kind == "dense"]
        config.setdefault("num_experts", config.get("num_local_experts", 64))
        config.setdefault("moe_intermediate_size", 896)
        config.setdefault("head_dim", 128)
        config.setdefault("norm_topk_prob", True)
        config.setdefault("use_sliding_window", True)
        config.setdefault("sliding_window", 1024)
        if config.get("rope_parameters") is None:
            config["rope_parameters"] = {
                "full_attention": {"rope_theta": 500000.0},
                "sliding_attention": {"rope_theta": 10000.0},
            }
        super().__init__(config)

    def rotary_embeddings(self, position_ids, dtype):
        return {window: _rotary(position_ids, self.head_dim, rope, dtype) for window, rope in self.rope.items()}

    def rotary_for_layer(self, layer, rotations):
        return rotations[self.layer_windows[layer.self_attn.index]]

    def run_layers(self, x, input_ids, rotations, masks, cache):
        for layer, window in zip(self.model.layers, self.layer_windows, strict=True):
            x = layer(x, self.rotary_for_layer(layer, rotations), masks[window], cache)
        return x
