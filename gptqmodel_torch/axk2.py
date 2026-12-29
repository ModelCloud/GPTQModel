# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A.X-K2 output-gated sparse MLA and routed experts."""

import torch
from torch import nn

from .attention import split_gated_query
from .checkpoint import rename_checkpoint_keys
from .deepseek import _RoutedMLP
from .deepseek_config import axk2_config
from .deepseek_v32 import (
    StandaloneDeepseekV32,
    _fp32_indexed_router_keys,
    _IndexedAttention,
    _IndexedLayer,
    _ScaledIndexer,
)
from .llama import _RMSNorm


class _AXK2GateMLP(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.activation_fn = nn.SiLU()
        self.fc1 = nn.Linear(width, rank, bias=False)
        self.fc2 = nn.Linear(rank, width, bias=False)

    def forward(self, x):
        return self.fc2(self.activation_fn(self.fc1(x)))


class _AXK2GatedNorm(nn.Module):
    norm_class = _RMSNorm

    def __init__(self, width, rank, eps, *, mlp=None):
        super().__init__()
        self.norm = self.norm_class(width, eps)
        self.mlp = _AXK2GateMLP(width, rank) if mlp is None else mlp

    def forward(self, x):
        x = self.norm(x)
        return x * self.mlp(x).sigmoid()


class _AXK2Indexer(_ScaledIndexer):
    pack_projections = False


class _AXK2Attention(_IndexedAttention):
    indexer_class = _AXK2Indexer
    query_expansion_name = "q_gate_proj"
    fused_query_gate = True

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.q_a_layernorm.eps = config["rms_norm_eps"]

    def expand_query(self, normalized, compressed):
        projected = self.q_gate_proj(torch.cat((normalized, compressed), dim=-1))
        return split_gated_query(projected, self.key_width + self.rope_width, self.value_width)


class _AXK2Experts(_RoutedMLP):
    # A.X-K2 explicitly fills inactive groups with zero.
    inactive_router_score = 0


class _AXK2Layer(_IndexedLayer):
    routed_mlp_class = _AXK2Experts
    attention_class = _AXK2Attention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        norm = (config["hidden_size"], config["gated_norm_rank"], config["rms_norm_eps"])
        self.input_layernorm = _AXK2GatedNorm(*norm)
        if isinstance(self.mlp, _RoutedMLP):
            self.post_attention_layernorm = _AXK2GatedNorm(*norm)


class StandaloneAXK2(StandaloneDeepseekV32):
    family = "axk2"
    layer_class = _AXK2Layer

    def __init__(self, config):
        super().__init__(axk2_config(config))
        self.keep_in_fp32 = _fp32_indexed_router_keys(self)
        self.unpacked_fp8_projections = {
            f"model.layers.{i}.self_attn.indexer.{path}.weight" for i in range(self.config["layers_hidden"]) for path in ("wq_b", "wk")
        }

    def normalize_checkpoint_index(self, index):
        def rename(name):
            return name.replace(".self_attn.q_b_proj.", ".self_attn.q_gate_proj.").replace(
                ".W_down.", ".mlp.fc1.",
            ).replace(".W_up.", ".mlp.fc2.")

        return super().normalize_checkpoint_index(rename_checkpoint_keys(index, rename, self.family))
