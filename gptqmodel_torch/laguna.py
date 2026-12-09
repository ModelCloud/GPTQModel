# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Laguna causal decoder with shared and routed experts."""

import math

import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys
from .laguna_attention import LagunaAttention, LagunaLinear, LagunaRotary
from .llama import _MLP, _Layer, _positive_float, _positive_int, _StandaloneDecoder
from .mixtral import apply_experts, normalize_expert_index
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection, softcap_logits


class _LagunaExperts(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        count = config["num_experts"]
        self.top_k = config["num_experts_per_tok"]
        self.normalize = config["norm_topk_prob"]
        self.softcap = config["moe_router_logit_softcapping"]
        self.scale = config["moe_routed_scaling_factor"]
        self.gate = LagunaLinear(config["hidden_size"], count, bias=False)
        self.gate.register_buffer("e_score_correction_bias", torch.zeros(count))
        expert = dict(config, intermediate_size=config["moe_intermediate_size"])
        self.experts = nn.ModuleList(_MLP(expert, group) for _ in range(count))
        shared_width = config["shared_expert_intermediate_size"]
        self.shared_experts = _MLP(dict(config, intermediate_size=shared_width), group) if shared_width else None

    def route(self, tokens):
        logits = softcap_logits(self.gate(tokens).float(), self.softcap or None)
        scores = logits.sigmoid()
        ranking = scores + self.gate.e_score_correction_bias
        experts = ranking.argsort(dim=-1, descending=True, stable=True)[..., :self.top_k]
        weights = scores.gather(-1, experts)
        if self.normalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights.to(tokens.dtype), experts

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, experts = self.route(tokens)
        routed = apply_experts(tokens, self.experts, experts, weights).reshape_as(hidden) * self.scale
        return routed if self.shared_experts is None else routed + self.shared_experts(hidden)


class _LagunaLayer(_Layer):
    attention_class = LagunaAttention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        mlp_class = _LagunaExperts if config["mlp_layer_types"][index] == "sparse" else None
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=mlp_class)


class StandaloneLaguna(_StandaloneDecoder):
    family = "laguna"
    layer_class = _LagunaLayer
    keep_in_fp32 = ("e_score_correction_bias",)

    def __init__(self, config):
        config = {
            "num_attention_heads": 48, "num_key_value_heads": 8, "head_dim": 128,
            "num_experts": 256, "num_experts_per_tok": 8, "shared_expert_intermediate_size": 512,
            "moe_intermediate_size": 512, "sliding_window": 512, "gating": True,
            "norm_topk_prob": True, "rms_norm_eps": 1e-6, "tie_word_embeddings": False,
            "moe_routed_scaling_factor": 1.0, "moe_router_logit_softcapping": 0.0, **config,
        }
        layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        if config.get("layer_types") is None:
            config["layer_types"] = ["full_attention"] * layers
        mlp = config.get("mlp_layer_types")
        if mlp is None:
            mlp = ["dense"] + ["sparse"] * (layers - 1)
        if not isinstance(mlp, list) or len(mlp) != layers or any(kind not in ("dense", "sparse") for kind in mlp):
            raise ValueError("Laguna requires a dense or sparse MLP type for every layer")
        config["mlp_layer_types"] = mlp
        kv = _positive_int(config["num_key_value_heads"], "num_key_value_heads")
        heads = config.get("num_attention_heads_per_layer")
        if heads is not None and (not isinstance(heads, list) or len(heads) != layers or any(
            type(count) is not int or count <= 0 or count % kv for count in heads
        )):
            raise ValueError("Laguna requires whole query groups for every layer's head count")
        experts = _positive_int(config["num_experts"], "num_experts")
        if _positive_int(config["num_experts_per_tok"], "num_experts_per_tok") > experts:
            raise ValueError("num_experts_per_tok exceeds num_experts")
        gate = config["gating"]
        if type(gate) is not bool and gate not in ("per-head", "per-element"):
            raise ValueError("Laguna gating must be per-head, per-element, or boolean")
        _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
        shared = config["shared_expert_intermediate_size"]
        if type(shared) is not int or shared < 0:
            raise ValueError("shared_expert_intermediate_size must be a nonnegative integer")
        _positive_float(config["moe_routed_scaling_factor"], "moe_routed_scaling_factor")
        cap = config["moe_router_logit_softcapping"]
        if type(cap) not in (int, float) or not math.isfinite(cap) or cap < 0:
            raise ValueError("moe_router_logit_softcapping must be finite and nonnegative")
        if type(config["norm_topk_prob"]) is not bool or any(
            config.get(key) for key in ("attention_bias", "mlp_bias", "qkv_bias", "moe_apply_router_weight_on_input")
        ):
            raise ValueError("Unsupported Laguna projection or router settings")
        super().__init__(dict(config, rope_parameters=None))
        self.config["rope_parameters"] = config.get("rope_parameters")
        self.rotary = LagunaRotary(config, self.head_dim)

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary(position_ids, dtype)

    def initialize_runtime_buffers(self, device):
        self.rotary.initialize_runtime_buffers(device)

    def project_logits(self, hidden):
        return fixed_row_projection(hidden, self.lm_head, CUDA_PROJECTION_TILE_ROWS)

    def normalize_checkpoint_index(self, index):
        config = self.config
        index = rename_checkpoint_keys(
            index, lambda name: name.replace(".mlp.shared_expert.", ".mlp.shared_experts.").replace(
                ".mlp.experts.e_score_correction_bias", ".mlp.gate.e_score_correction_bias",
            ), "Laguna",
        )
        return normalize_expert_index(
            index, config["num_experts"], config["hidden_size"], config["moe_intermediate_size"], "Laguna",
        )
