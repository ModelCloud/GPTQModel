# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite MoE text decoders with routed and optional shared feed-forward branches."""

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .granite import StandaloneGranite, _GraniteSWAAttention
from .llama import _MLP, _Attention, _positive_int, _RMSNorm, packed_linear
from .mixtral import apply_experts, normalize_expert_index


class _GraniteExperts(nn.Module):
    def __init__(self, config, group, *, stable_routing=True):
        super().__init__()
        count = config["local_experts"]
        self.router = nn.Linear(config["hidden_size"], count, bias=False)
        self.experts = nn.ModuleList(_MLP(config, group) for _ in range(count))
        self.top_k = config["experts_per_token"]
        self.stable_routing = stable_routing

    def forward(self, x):
        tokens = x.flatten(0, 1)
        scores = self.router(tokens)
        if self.stable_routing:
            selected = scores.argsort(dim=-1, descending=True, stable=True)[:, : self.top_k]
            chosen = scores.gather(-1, selected)
        else:
            chosen, selected = scores.topk(self.top_k, dim=-1)
        weights = chosen.softmax(-1, dtype=torch.float32).to(x.dtype)
        return apply_experts(tokens, self.experts, selected, weights).reshape_as(x)


class _SharedExperts(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["shared_intermediate_size"]
        self.input_linear = packed_linear(config, width, 2 * inner, group, False)
        self.output_linear = packed_linear(config, inner, width, group, False)

    def forward(self, x):
        gate, up = self.input_linear(x).chunk(2, dim=-1)
        return self.output_linear(F.silu(gate) * up)


def export_granite_shared_experts_key(name):
    return name.replace(".shared_experts.", ".shared_mlp.")


class _GraniteMoeLayer(nn.Module):
    attention_class = _Attention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = self.attention_class(config, index, heads, kv_heads, head_dim, group)
        self.self_attn.scale = config["attention_multiplier"]
        self.residual_multiplier = config["residual_multiplier"]
        self.block_sparse_moe = _GraniteExperts(config, group)
        self.shared_experts = _SharedExperts(config, group) if config.get("shared_intermediate_size") else None
        self.input_layernorm = _RMSNorm(config["hidden_size"], config.get("rms_norm_eps", 1e-6))
        self.post_attention_layernorm = _RMSNorm(config["hidden_size"], config.get("rms_norm_eps", 1e-6))

    def forward(self, x, rotations, mask, cache):
        x = x + self.residual_multiplier * self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        normalized = self.post_attention_layernorm(x)
        update = self.block_sparse_moe(normalized)
        if self.shared_experts is not None:
            update = update + self.shared_experts(normalized)
        return x + self.residual_multiplier * update


class StandaloneGraniteMoe(StandaloneGranite):
    family = "granitemoe"
    layer_class = _GraniteMoeLayer
    supports_shared_experts = False

    checkpoint_export_key = staticmethod(export_granite_shared_experts_key)

    def __init__(self, config):
        config = dict(config)
        count = _positive_int(config.setdefault("local_experts", 8), "local_experts")
        if _positive_int(config.setdefault("experts_per_token", 2), "experts_per_token") > count:
            raise ValueError("num_experts_per_tok exceeds num_local_experts")
        shared = config.get("shared_intermediate_size", 0)
        if type(shared) is not int or shared < 0 or (shared and not self.supports_shared_experts):
            raise ValueError("Invalid shared_intermediate_size for Granite MoE")
        if config.get("mlp_bias"):
            raise ValueError("Granite MoE uses bias-free feed-forward projections")
        super().__init__(config)

    def normalize_checkpoint_index(self, index):
        return normalize_granite_expert_index(index, self.config)


def normalize_granite_expert_index(index, config):
    aliases = {
        ".block_sparse_moe.input_linear.weight": ".block_sparse_moe.experts.gate_up_proj",
        ".block_sparse_moe.output_linear.weight": ".block_sparse_moe.experts.down",
        ".block_sparse_moe.router.layer.weight": ".block_sparse_moe.router.weight",
    }
    refs = {}
    for name, ref in index.refs.items():
        for old, new in aliases.items():
            if name.endswith(old):
                name = name[: -len(old)] + new
                break
        if name in refs:
            raise ValueError(f"Conflicting Granite MoE checkpoint aliases for {name}")
        refs[name] = ref
    if refs.keys() != index.refs.keys():
        index = CheckpointIndexView(refs)
    return normalize_expert_index(
        index,
        config["local_experts"],
        config["hidden_size"],
        config["intermediate_size"],
        config["model_type"],
        module="block_sparse_moe",
    )


class StandaloneGraniteMoeShared(StandaloneGraniteMoe):
    family = "granitemoeshared"
    supports_shared_experts = True


class _GraniteMoeSWALayer(_GraniteMoeLayer):
    attention_class = _GraniteSWAAttention


class StandaloneGraniteMoeSWA(StandaloneGraniteMoeShared):
    family = "granitemoe_swa"
    layer_class = _GraniteMoeSWALayer
    uses_swa_schedule = True
