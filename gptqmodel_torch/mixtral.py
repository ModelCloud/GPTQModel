# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Mixtral decoder and native expert-bank checkpoint views."""

import re
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .llama import _Attention, _Layer, _positive_int, _RMSNorm, _StandaloneDecoder, packed_linear


class _Expert(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        self.gate_proj = packed_linear(config, width, inner, group, False)
        self.up_proj = packed_linear(config, width, inner, group, False)
        self.down_proj = packed_linear(config, inner, width, group, False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MixtralMoE(nn.Module):
    def __init__(self, config, group, *, renormalize=True):
        super().__init__()
        count = config["num_local_experts"]
        self.top_k = config["num_experts_per_tok"]
        self.renormalize = renormalize
        self.gate = nn.Linear(config["hidden_size"], count, bias=False)
        self.experts = nn.ModuleList(_Expert(config, group) for _ in range(count))

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        probabilities = self.gate(tokens).softmax(-1, dtype=torch.float32)
        experts = probabilities.argsort(dim=-1, descending=True, stable=True)[:, : self.top_k]
        weights = probabilities.gather(-1, experts)
        if self.renormalize:
            weights = weights / weights.sum(-1, keepdim=True)
        weights = weights.to(tokens.dtype)
        result = torch.zeros_like(tokens)
        for index, expert in enumerate(self.experts):
            rows, slots = torch.where(experts == index)
            if rows.numel():
                result.index_add_(0, rows, expert(tokens[rows]) * weights[rows, slots, None])
        return result.reshape_as(hidden)


class _MixtralLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _Attention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _MixtralMoE(config, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _RMSNorm(width, eps)
        self.post_attention_layernorm = _RMSNorm(width, eps)


class _ExpertIndex:
    def __init__(self, refs):
        self.refs = refs

    def keys(self):
        return self.refs.keys()

    def load(self, *, granularity):
        for name, ref in self.refs.items():
            # Load under the original header name so datashoal can verify the
            # byte interval against that tensor even when this is an alias.
            yield replace(ref, name=name), ref.load()


class StandaloneMixtral(_StandaloneDecoder):
    """Mixtral with dense routing, independently packed experts, and GQA."""

    family = "mixtral"
    layer_class = _MixtralLayer

    def __init__(self, config):
        config = dict(config)
        config.setdefault("num_local_experts", 8)
        config.setdefault("num_experts_per_tok", 2)
        config.setdefault("rms_norm_eps", 1e-5)
        config.setdefault("rope_theta", 1000000.0)
        config.setdefault("num_key_value_heads", 8)
        count = _positive_int(config["num_local_experts"], "num_local_experts")
        top_k = _positive_int(config["num_experts_per_tok"], "num_experts_per_tok")
        if top_k > count:
            raise ValueError("num_experts_per_tok exceeds num_local_experts")
        if config.get("attention_bias") or config.get("mlp_bias"):
            raise ValueError("Mixtral requires bias-free attention and expert projections")
        super().__init__(config)

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["num_local_experts"],
            self.config["hidden_size"],
            self.config["intermediate_size"],
            "Mixtral",
        )


def normalize_expert_index(index, count, width, inner, family):
    """Resolve split and fused expert tensors using bounded safetensors byte ranges."""
    refs = {}

    def insert(name, ref):
        if name in refs:
            raise ValueError(f"Conflicting {family} checkpoint aliases for {name}")
        refs[name] = ref

    for source, ref in index.refs.items():
        name = source
        if family == "Mixtral":
            name = source.replace(".block_sparse_moe.", ".mlp.")
            name = re.sub(
                r"(\.mlp\.experts\.\d+)\.w([123])\.",
                lambda match: match[1] + "." + {"1": "gate_proj", "2": "down_proj", "3": "up_proj"}[match[2]] + ".",
                name,
            )
        bank = re.fullmatch(r"(model\.layers\.\d+\.mlp\.experts)\.(gate_up_proj|down_proj)", name)
        if bank is None:
            insert(name, ref)
            continue
        is_gate_up = bank[2] == "gate_up_proj"
        parts = ("gate_proj", "up_proj") if is_gate_up else ("down_proj",)
        rows, columns = (inner, width) if is_gate_up else (width, inner)
        if ref.shape != (count, len(parts) * rows, columns) or ref.dtype not in (
            torch.float16,
            torch.float32,
            torch.bfloat16,
        ):
            raise ValueError(f"Invalid {family} expert bank {source}: {ref.shape}, {ref.dtype}")
        size = ref.wire.nbytes // (count * len(parts))
        begin = ref.wire.begin
        for expert in range(count):
            for projection in parts:
                key = f"{bank[1]}.{expert}.{projection}.weight"
                wire = ref.wire._replace(shape=(rows, columns), begin=begin, end=begin + size)
                insert(key, replace(ref, wire=wire))
                begin += size
    return _ExpertIndex(refs) if refs.keys() != index.refs.keys() else index
