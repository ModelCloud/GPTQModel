# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A.X-K2 output-gated sparse MLA and routed experts."""

import torch
from torch import nn

from .attention import split_gated_query
from .checkpoint import rename_checkpoint_keys
from .deepseek import _RoutedMLP
from .deepseek_v32 import (
    StandaloneDeepseekV32,
    _fp32_indexed_router_keys,
    _IndexedAttention,
    _IndexedLayer,
    _ScaledIndexer,
)
from .llama import _positive_int, _RMSNorm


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
        self.q_a_layernorm.eps = config.get("rms_norm_eps", 1e-6)

    def expand_query(self, normalized, compressed):
        projected = self.q_gate_proj(torch.cat((normalized, compressed), dim=-1))
        return split_gated_query(projected, self.key_width + self.rope_width, self.value_width)


class _AXK2Layer(_IndexedLayer):
    attention_class = _AXK2Attention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        norm = (config["hidden_size"], config["gated_norm_rank"], config.get("rms_norm_eps", 1e-6))
        self.input_layernorm = _AXK2GatedNorm(*norm)
        if isinstance(self.mlp, _RoutedMLP):
            self.post_attention_layernorm = _AXK2GatedNorm(*norm)


class StandaloneAXK2(StandaloneDeepseekV32):
    family = "axk2"
    layer_class = _AXK2Layer

    def __init__(self, config):
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        settings = {"gated_norm_rank": 16, "first_k_dense_replace": 1, **config}
        _positive_int(settings["gated_norm_rank"], "gated_norm_rank")
        if any(settings.get(flag, True) is not True for flag in ("gated_norm", "attention_output_gate", "attn_gate_fused")):
            raise ValueError("A.X-K2 requires gated layer norms and a fused query/output gate")
        if settings.get("scoring_func", "sigmoid") != "sigmoid":
            raise ValueError("A.X-K2 requires sigmoid expert scoring")
        schedule = settings.get("mlp_layer_types")
        if schedule is None:
            frequency = _positive_int(settings.get("moe_layer_freq", 1), "moe_layer_freq")
            first_sparse = settings["first_k_dense_replace"]
            schedule = ["sparse" if i >= first_sparse and i % frequency == 0 else "dense" for i in range(count)]
        if len(schedule) != count or any(kind not in ("dense", "sparse") for kind in schedule):
            raise ValueError("A.X-K2 requires a dense or sparse MLP mode for every layer")
        settings["mlp_layer_types"] = schedule
        if "n_group" in settings and settings["n_group"] is None and settings.get("topk_group") is None:
            settings.update(n_group=1, topk_group=1)
        super().__init__(settings)
        self.keep_in_fp32 = _fp32_indexed_router_keys(self)
        self.unpacked_fp8_projections = {
            f"model.layers.{i}.self_attn.indexer.{path}.weight" for i in range(count) for path in ("wq_b", "wk")
        }

    def normalize_checkpoint_index(self, index):
        def rename(name):
            return name.replace(".self_attn.q_b_proj.", ".self_attn.q_gate_proj.").replace(
                ".W_down.", ".mlp.fc1.",
            ).replace(".W_up.", ".mlp.fc2.")

        return super().normalize_checkpoint_index(rename_checkpoint_keys(index, rename, self.family))
