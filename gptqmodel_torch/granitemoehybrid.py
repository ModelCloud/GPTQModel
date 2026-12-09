# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite hybrid layers with routed and shared feed-forward branches."""

from torch import nn

from .granite import StandaloneGranite
from .granitemoe import _GraniteExperts, _SharedMLP, normalize_granite_expert_index
from .hybrid_decoder import HybridDecoder
from .llama import _Attention, _positive_int, _RMSNorm
from .mamba2 import _Mixer


class _Layer(nn.Module):
    def __init__(self, c, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.input_layernorm = _RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.post_attention_layernorm = _RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.residual_multiplier = c.get("residual_multiplier", 1.0)
        self.full_attention = c["layers_block_type"][index] == "full_attention"
        if self.full_attention:
            self.self_attn = _Attention(c, index, heads, kv_heads, head_dim, group)
            self.self_attn.scale = c.get("attention_multiplier", 1.0)
        else:
            self.mamba = _Mixer.from_hybrid_config(c, index, group)
        self.block_sparse_moe = _GraniteExperts(c, group, stable_routing=False) if c["num_local_experts"] else None
        self.shared_mlp = _SharedMLP(c, group) if c["shared_intermediate_size"] else None

    def forward(self, x, rotations, mask, recurrent_mask, cache):
        h = self.input_layernorm(x)
        if self.full_attention:
            update = self.self_attn(h, rotations, mask, cache)
        else:
            update = self.mamba(h, recurrent_mask, cache)
        residual = x + update * self.residual_multiplier
        h = self.post_attention_layernorm(residual)
        update = self.block_sparse_moe(h) if self.block_sparse_moe is not None else 0
        if self.shared_mlp is not None:
            update = update + self.shared_mlp(h)
        return residual + update * self.residual_multiplier


class StandaloneGraniteMoeHybrid(HybridDecoder, StandaloneGranite):
    family = "granitemoehybrid"
    final_norm_name = "norm"
    layer_class = _Layer

    def __init__(self, config):
        c = {
            "rms_norm_eps": 1e-6,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "shared_intermediate_size": 1024,
            **config,
        }
        count = _positive_int(c.get("num_hidden_layers"), "num_hidden_layers")
        schedule = c.pop("layer_types", None)
        if schedule is None:
            schedule = c.get("layers_block_type")
        if schedule is None:
            schedule = ["linear_attention"] * count
        types = {
            "mamba": "linear_attention",
            "attention": "full_attention",
            "linear_attention": "linear_attention",
            "full_attention": "full_attention",
        }
        if not isinstance(schedule, list) or len(schedule) != count or any(kind not in types for kind in schedule):
            raise ValueError("Invalid Granite hybrid layer schedule")
        for key in ("num_local_experts", "shared_intermediate_size"):
            if type(c[key]) is not int or c[key] < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if (
            c["num_local_experts"]
            and _positive_int(c["num_experts_per_tok"], "num_experts_per_tok") > c["num_local_experts"]
        ):
            raise ValueError("Granite hybrid routing selects more experts than available")
        if c.get("position_embedding_type") not in (None, "nope", "rope") or c.get("mlp_bias"):
            raise ValueError("Unsupported Granite hybrid decoder configuration")
        super().__init__({**c, "layers_block_type": [types[kind] for kind in schedule]})

    def rotary_embeddings(self, position_ids, dtype):
        if self.config.get("position_embedding_type") == "rope":
            return super().rotary_embeddings(position_ids, dtype)
        return None

    def normalize_checkpoint_index(self, index):
        return normalize_granite_expert_index(index, self.config)
