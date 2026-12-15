# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone ERNIE 4.5 dense and text MoE decoders."""

from types import SimpleNamespace

from torch import nn

from .attention import eager_gqa
from .checkpoint import rename_checkpoint_keys
from .ernie45_layers import Ernie4_5_MoeTopKRouter, ernie_rotary_qk
from .ernie_config import ernie45_config, ernie45_moe_config
from .llama import _MLP, _Attention, _Layer, _StandaloneDecoder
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
        self.router = Ernie4_5_MoeTopKRouter(SimpleNamespace(**config))
        routed = {**config, "intermediate_size": inner, "mlp_bias": False}
        self.experts = nn.ModuleList(_MLP(routed, group) for _ in range(count))
        shared_width = inner * config["moe_num_shared_experts"]
        self.shared_experts = _MLP({**config, "intermediate_size": shared_width}, group) if shared_width else None

    def forward(self, hidden):
        tokens = hidden.flatten(0, -2)
        _, weights, indices = self.router(tokens)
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
        super().__init__(ernie45_config(config))


class StandaloneErnie45Moe(StandaloneErnie45):
    family = "ernie4_5_moe"
    layer_class = _ErnieMoeLayer
    auxiliary_tensor_prefixes = ("model.mtp_block.", "model.mtp_emb_norm.", "model.mtp_hidden_norm.", "model.mtp_linear_proj.")

    def __init__(self, config):
        config = ernie45_moe_config(config)
        super().__init__(config)
        if self.config["attention_bias"]:
            self.lm_head.bias = nn.Parameter(self.lm_head.weight.new_zeros(config["vocab"]))
        self.keep_in_fp32 = {"e_score_correction_bias"} | {
            f"model.layers.{index}.mlp.router.weight" for index in config["moe_layers"]
        }

    def normalize_checkpoint_index(self, index):
        original = ".mlp.moe_statics.e_score_correction_bias"
        canonical = ".mlp.router.moe_statics.e_score_correction_bias"

        def normalize_router_key(name):
            return name.removesuffix(original) + canonical if name.endswith(original) else name

        index = rename_checkpoint_keys(index, normalize_router_key, self.family)
        return normalize_expert_index(
            index, self.config["moe_num_experts"], self.config["hidden_size"],
            self.config["moe_intermediate_size"], self.family,
        )
