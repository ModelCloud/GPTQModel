# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite hybrid layers with routed and shared feed-forward branches."""

from torch import nn

from .granite import StandaloneGranite
from .granitemoe import (
    _GraniteExperts,
    _SharedExperts,
    export_granite_shared_experts_key,
    normalize_granite_expert_index,
)
from .hybrid_config import granite_moe_hybrid_config
from .hybrid_decoder import HybridDecoder
from .llama import _Attention, _RMSNorm
from .mamba2 import _Mixer


class _Layer(nn.Module):
    def __init__(self, c, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.input_layernorm = _RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.post_attention_layernorm = _RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.residual_multiplier = c["residual_multiplier"]
        self.full_attention = c["layers_block_type"][index] == "full_attention"
        if self.full_attention:
            self.self_attn = _Attention(c, index, heads, kv_heads, head_dim, group)
            self.self_attn.scale = c["attention_multiplier"]
        else:
            self.mamba = _Mixer(c["mamba_settings"], index, group)
        self.block_sparse_moe = _GraniteExperts(c, group, stable_routing=False) if c["local_experts"] else None
        self.shared_experts = _SharedExperts(c, group) if c["shared_intermediate_size"] else None

    def forward(self, x, rotations, mask, recurrent_mask, cache):
        h = self.input_layernorm(x)
        if self.full_attention:
            update = self.self_attn(h, rotations, mask, cache)
        else:
            update = self.mamba(h, recurrent_mask, cache)
        residual = x + update * self.residual_multiplier
        h = self.post_attention_layernorm(residual)
        update = self.block_sparse_moe(h) if self.block_sparse_moe is not None else 0
        if self.shared_experts is not None:
            update = update + self.shared_experts(h)
        return residual + update * self.residual_multiplier


class StandaloneGraniteMoeHybrid(HybridDecoder, StandaloneGranite):
    family = "granitemoehybrid"
    final_norm_name = "norm"
    layer_class = _Layer
    checkpoint_export_key = staticmethod(export_granite_shared_experts_key)

    def __init__(self, config):
        super().__init__(granite_moe_hybrid_config(config))

    def rotary_embeddings(self, position_ids, dtype):
        if self.config.get("position_embedding_type") == "rope":
            return super().rotary_embeddings(position_ids, dtype)
        return None

    def normalize_checkpoint_index(self, index):
        return normalize_granite_expert_index(index, self.config)
