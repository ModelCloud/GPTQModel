# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM5 MoE with a fused query and output gate per head."""

import torch

from .attention import bounded_math_attention, split_gated_query, split_heads
from .checkpoint import rename_checkpoint_keys
from .deepseek import _RoutedMLP
from .glm4_moe import _GroupedQueryExpertDecoder, _GroupedQueryExpertLayer
from .grouped_expert_config import minicpm5_moe_config
from .llama import _Attention, _FixedRowRMSNorm
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection


class _MiniCPM5Attention(_Attention):
    query_projection_name = "q_gate_proj"
    query_projection_multiplier = 2

    def forward(self, x, rotations, mask, cache, *, cache_slot=None):
        projected_query, projected_key, projected_value = self.project_qkv(x)
        query, gate = split_gated_query(projected_query, self.head_dim)
        key, value = (split_heads(states, self.head_dim).transpose(1, 2) for states in (projected_key, projected_value))
        query, key, value = self.position_and_cache(
            query.transpose(1, 2), key, value, rotations, cache, cache_slot=cache_slot,
        )
        context = self.attention_context(x, query, key, value, mask).transpose(1, 2)
        return self.project_output((context * gate.sigmoid()).flatten(2))

    def attend(self, q, k, v, mask):
        if q.dtype in (torch.float16, torch.bfloat16):
            return bounded_math_attention(q, k, v, mask, self.head_dim ** -0.5)
        return super().attend(q, k, v, mask)


class _MiniCPM5Experts(_RoutedMLP):
    def router_logits(self, tokens):
        device_type = tokens.device.type if isinstance(tokens.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            return fixed_row_projection(tokens, super().router_logits, CUDA_PROJECTION_TILE_ROWS)


class _MiniCPM5Layer(_GroupedQueryExpertLayer):
    attention_class = _MiniCPM5Attention
    norm_class = _FixedRowRMSNorm
    routed_mlp_class = _MiniCPM5Experts


class StandaloneMiniCPM5MoE(_GroupedQueryExpertDecoder):
    family = "minicpm5_moe"
    layer_class = _MiniCPM5Layer
    norm_class = _FixedRowRMSNorm

    def __init__(self, config):
        super().__init__(minicpm5_moe_config(config))
        self.config["architectures"] = config.get("architectures")

    def project_logits(self, hidden):
        return fixed_row_projection(hidden, super().project_logits, CUDA_PROJECTION_TILE_ROWS)

    def normalize_checkpoint_index(self, index):
        # Published checkpoints name the fused query and gate projection ``q`` or
        # ``q_proj``; both map onto the canonical ``q_gate_proj`` module.
        def normalize_query(name):
            return (
                name.replace(".self_attn.q_proj.", ".self_attn.q_gate_proj.")
                .replace(".self_attn.q.", ".self_attn.q_gate_proj.")
            )

        index = rename_checkpoint_keys(index, normalize_query, "MiniCPM5 MoE")
        return super().normalize_checkpoint_index(index)
