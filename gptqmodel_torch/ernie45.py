# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone ERNIE 4.5 dense and text MoE decoders."""

from types import SimpleNamespace

from torch import nn

from .attention import eager_gqa
from .checkpoint import rename_checkpoint_keys
from .ernie45_layers import Ernie4_5_MoeTopKRouter, ernie_rotary_qk
from .llama import _MLP, _Attention, _Layer, _positive_float, _positive_int, _StandaloneDecoder
from .mixtral import apply_experts, normalize_expert_index


class _ErnieAttention(_Attention):
    def position_qk(self, query, key, rotations):
        return ernie_rotary_qk(query, key, *rotations)

    def attend(self, query, key, value, mask):
        # Eager attention rounds the softmax weights before the value reduction.
        result, _ = eager_gqa(
            query, key, value, mask, self.head_dim ** -0.5, self.repeats, 0.0, False, causal=True,
        )
        return result.transpose(1, 2)


class _ErnieLayer(_Layer):
    attention_class = _ErnieAttention


class _ErnieExperts(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        inner = config["moe_intermediate_size"]
        count = config["moe_num_experts"]
        self.gate = Ernie4_5_MoeTopKRouter(SimpleNamespace(**config))
        routed = {**config, "intermediate_size": inner, "mlp_bias": False}
        self.experts = nn.ModuleList(_MLP(routed, group) for _ in range(count))
        shared_width = inner * config["moe_num_shared_experts"]
        self.shared_experts = _MLP({**config, "intermediate_size": shared_width}, group) if shared_width else None

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        _, weights, indices = self.gate(tokens)
        output = apply_experts(tokens, self.experts, indices, weights)
        if self.shared_experts is not None:
            output = output + self.shared_experts(tokens)
        return output.reshape_as(hidden)


class _ErnieMoeLayer(_ErnieLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        if index in config["moe_layers"]:
            self.mlp_class = _ErnieExperts
        super().__init__(config, index, heads, kv_heads, head_dim, group)


class StandaloneErnie45(_StandaloneDecoder):
    family = "ernie4_5"
    layer_class = _ErnieLayer

    def __init__(self, config):
        bias = config.get("use_bias") is True
        if config.get("use_bias") is not None and type(config["use_bias"]) is not bool:
            raise ValueError("ERNIE use_bias must be a boolean or null")
        super().__init__({
            "tie_word_embeddings": True, "rms_norm_eps": 1e-5,
            **config, "attention_bias": bias, "mlp_bias": bias,
        })


class StandaloneErnie45Moe(StandaloneErnie45):
    family = "ernie4_5_moe"
    layer_class = _ErnieMoeLayer
    auxiliary_tensor_prefixes = ("model.mtp_block.", "model.mtp_emb_norm.", "model.mtp_hidden_norm.", "model.mtp_linear_proj.")

    def __init__(self, config):
        config = {
            "moe_num_experts": 64, "moe_k": 6, "moe_intermediate_size": 1536, "moe_num_shared_experts": 2,
            "moe_norm_min": 1e-12, "moe_layer_start_index": 1, "moe_layer_end_index": -1, "moe_layer_interval": 1,
            **config,
        }
        experts = _positive_int(config["moe_num_experts"], "moe_num_experts")
        if _positive_int(config["moe_k"], "moe_k") > experts:
            raise ValueError("ERNIE moe_k exceeds moe_num_experts")
        _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
        _positive_float(config["moe_norm_min"], "moe_norm_min")
        shared = config["moe_num_shared_experts"]
        if type(shared) is not int or shared < 0:
            raise ValueError("ERNIE moe_num_shared_experts must be a nonnegative integer")
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        start, end = config["moe_layer_start_index"], config["moe_layer_end_index"]
        step = _positive_int(config["moe_layer_interval"], "moe_layer_interval")
        if type(start) is not int or type(end) is not int or start < 0 or end < -1:
            raise ValueError("Invalid ERNIE MoE layer schedule")
        if end == -1:
            end = count - 1
        config["moe_layers"] = tuple(range(start, min(end + 1, count), step))
        # The MoE checkpoint fixes head width to hidden_size / num_attention_heads.
        config.pop("head_dim", None)
        super().__init__(config)
        if self.config["attention_bias"]:
            self.lm_head.bias = nn.Parameter(self.lm_head.weight.new_zeros(config["vocab_size"]))
        self.keep_in_fp32 = {"e_score_correction_bias"} | {
            f"model.layers.{index}.mlp.gate.weight" for index in config["moe_layers"]
        }

    def normalize_checkpoint_index(self, index):
        original = ".mlp.moe_statics.e_score_correction_bias"
        canonical = ".mlp.gate.moe_statics.e_score_correction_bias"

        def normalize_router_key(name):
            return name.removesuffix(original) + canonical if name.endswith(original) else name

        index = rename_checkpoint_keys(index, normalize_router_key, self.family)
        return normalize_expert_index(
            index, self.config["moe_num_experts"], self.config["hidden_size"],
            self.config["moe_intermediate_size"], self.family,
        )
