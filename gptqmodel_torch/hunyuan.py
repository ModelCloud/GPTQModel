# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Hunyuan v1 dense and mixture-of-experts text decoders."""

from functools import partial

from torch import nn

from .activations import ACT2FN
from .hunyuan_config import hunyuan_config, hunyuan_moe_config
from .hunyuan_layers import hunyuan_position_qk, hunyuan_route
from .llama import _Attention, _Layer, _RMSNorm, _ScaledRotaryDecoder, packed_linear
from .llama_layers import GatedMLP
from .mixtral import apply_experts, normalize_expert_index


class _HunyuanAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        epsilon = config["rms_norm_eps"]
        self.query_layernorm = _RMSNorm(head_dim, epsilon)
        self.key_layernorm = _RMSNorm(head_dim, epsilon)

    def position_qk(self, query, key, rotations):
        return hunyuan_position_qk(query, key, rotations, self.query_layernorm, self.key_layernorm)


class _HunyuanMLP(GatedMLP):
    def __init__(self, config, group):
        super().__init__(
            config["hidden_size"], config["intermediate_size"], bias=False,
            linear=partial(packed_linear, config, group_size=group),
        )
        self.act_fn = ACT2FN[config["hidden_act"]]

    def forward(self, x, activation=None):
        return super().forward(x, self.act_fn if activation is None else activation)


class _HunyuanLayer(_Layer):
    attention_class = _HunyuanAttention
    mlp_class = _HunyuanMLP


class _HunyuanMoe(nn.Module):
    def __init__(self, config, group, *, index):
        super().__init__()
        self.top_k = config["moe_topk"][index]
        self.router = nn.Module()
        self.router.wg = nn.Linear(config["hidden_size"], config["experts"], bias=False)
        self.experts = nn.ModuleList(_HunyuanMLP(config, group) for _ in range(config["experts"]))
        self.shared_experts = _HunyuanMLP(config, group)

    def forward(self, hidden):
        tokens = hidden.flatten(0, -2)
        _, weights, indices = hunyuan_route(self.router.wg, tokens, self.top_k)
        routed = apply_experts(tokens, self.experts, indices, weights)
        return self.shared_experts(hidden) + routed.reshape_as(hidden)


class _HunyuanMoeLayer(_HunyuanLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        self.mlp_class = partial(_HunyuanMoe, index=index)
        super().__init__(config, index, heads, kv_heads, head_dim, group)


class StandaloneHunyuan(_ScaledRotaryDecoder):
    family = "hunyuan_v1_dense"
    layer_class = _HunyuanLayer

    def __init__(self, config):
        super().__init__(hunyuan_config(config))


class StandaloneHunyuanMoe(StandaloneHunyuan):
    family = "hunyuan_v1_moe"
    layer_class = _HunyuanMoeLayer

    @staticmethod
    def checkpoint_export_key(name):
        return name.replace(".shared_experts.", ".shared_mlp.")

    def __init__(self, config):
        config = hunyuan_moe_config(config)
        super().__init__(config)
        self.keep_in_fp32 = {f"model.layers.{index}.mlp.router.wg.weight" for index in range(config["layers_hidden"])}

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index, self.config["experts"], self.config["hidden_size"],
            self.config["intermediate_size"], self.family,
        )
