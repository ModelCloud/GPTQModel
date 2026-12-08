# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Hunyuan v1 dense and mixture-of-experts text decoders."""

from functools import partial

from torch import nn

from .activations import ACT2FN
from .hunyuan_layers import hunyuan_position_qk, hunyuan_rope_parameters, hunyuan_route
from .llama import _Attention, _Layer, _positive_int, _RMSNorm, _ScaledRotaryDecoder, packed_linear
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
        self.gate = nn.Module()
        self.gate.wg = nn.Linear(config["hidden_size"], config["num_experts"], bias=False)
        self.experts = nn.ModuleList(_HunyuanMLP(config, group) for _ in range(config["num_experts"]))
        self.shared_mlp = _HunyuanMLP(config, group)

    def forward(self, hidden):
        tokens = hidden.flatten(0, -2)
        _, weights, indices = hunyuan_route(self.gate.wg, tokens, self.top_k)
        routed = apply_experts(tokens, self.experts, indices, weights)
        return self.shared_mlp(hidden) + routed.reshape_as(hidden)


class _HunyuanMoeLayer(_HunyuanLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        self.mlp_class = partial(_HunyuanMoe, index=index)
        super().__init__(config, index, heads, kv_heads, head_dim, group)


class StandaloneHunyuan(_ScaledRotaryDecoder):
    family = "hunyuan_v1_dense"
    layer_class = _HunyuanLayer

    def __init__(self, config):
        config = {"rms_norm_eps": 1e-5, "hidden_act": "silu", **config}
        if config["hidden_act"] not in ACT2FN or config.get("mlp_bias"):
            raise ValueError("Hunyuan requires a supported activation and bias-free MLP")
        if config.get("sliding_window") is not None:
            raise ValueError("Hunyuan requires full causal attention")
        if config.get("use_cla") or config.get("use_qk_norm") is False:
            raise ValueError("Hunyuan requires per-head query and key normalization and distinct layer KV projections")
        heads = _positive_int(config.get("num_attention_heads"), "num_attention_heads")
        width = _positive_int(config.get("hidden_size"), "hidden_size")
        head_dim = config.get("head_dim")
        head_dim = _positive_int(width // heads if head_dim is None else head_dim, "head_dim")
        parameters = config.get("rope_parameters")
        if parameters is None:
            parameters = config.get("rope_scaling")
        config["rope_parameters"] = hunyuan_rope_parameters(parameters, config.get("rope_theta", 10000), head_dim)
        super().__init__(config)


class StandaloneHunyuanMoe(StandaloneHunyuan):
    family = "hunyuan_v1_moe"
    layer_class = _HunyuanMoeLayer

    def __init__(self, config):
        experts = _positive_int(config.get("num_experts", 1), "num_experts")
        layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        top_k = config.get("moe_topk", 1)
        if type(top_k) is int:
            top_k = [top_k] * layers
        if not isinstance(top_k, list) or len(top_k) != layers or any(
            type(value) is not int or not 1 <= value <= experts for value in top_k
        ):
            raise ValueError("Hunyuan moe_topk must select a valid expert count for each layer")
        super().__init__({**config, "num_experts": experts, "moe_topk": top_k})
        self.keep_in_fp32 = {f"model.layers.{index}.mlp.gate.wg.weight" for index in range(layers)}

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index, self.config["num_experts"], self.config["hidden_size"],
            self.config["intermediate_size"], self.family,
        )
