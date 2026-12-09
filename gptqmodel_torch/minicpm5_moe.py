# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM5 MoE with a fused query and output gate per head."""

import torch

from .attention import bounded_math_attention, split_gated_query, split_heads
from .checkpoint import rename_checkpoint_keys
from .deepseek import _RoutedMLP
from .glm4_moe import _GroupedQueryExpertDecoder, _GroupedQueryExpertLayer
from .llama import _Attention, _FixedRowRMSNorm, _positive_int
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
        settings = {
            "vocab_size": 130560, "hidden_size": 2048, "intermediate_size": 8192,
            "num_hidden_layers": 28, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
            "max_position_embeddings": 524288, "rope_theta": 5e6, "rms_norm_eps": 1e-6,
            "moe_intermediate_size": 512, "num_experts_per_tok": 16, "n_routed_experts": 160,
            "n_shared_experts": 1, "n_group": 1, "topk_group": 1, "norm_topk_prob": True,
            "routed_scaling_factor": 3.66, "first_k_dense_replace": 1, "num_nextn_predict_layers": 0,
            "tie_word_embeddings": False, **config,
        }
        architectures = config.get("architectures")
        if architectures == ["MiniCPM5MoeForCausalLM"]:
            settings["architectures"] = ["MiniCPM5MoEForCausalLM"]
        count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        if settings.get("use_gated_attention", True) is not True or settings.get("sliding_window") is not None:
            raise ValueError("MiniCPM5 MoE requires output-gated full causal attention")
        schedule = settings.get("mlp_layer_types")
        if schedule is None:
            dense = settings["first_k_dense_replace"]
            if type(dense) is not int or not 0 <= dense <= count:
                raise ValueError("Invalid MiniCPM5 MoE dense prefix")
            settings["mlp_layer_types"] = ["dense"] * dense + ["sparse"] * (count - dense)
        elif not isinstance(schedule, list) or len(schedule) != count or any(
            kind not in ("dense", "sparse") for kind in schedule
        ):
            raise ValueError("MiniCPM5 MoE requires a dense or sparse MLP type for every layer")
        super().__init__(settings, rotary_fraction=1.0)
        self.config["architectures"] = architectures

    def project_logits(self, hidden):
        return fixed_row_projection(hidden, super().project_logits, CUDA_PROJECTION_TILE_ROWS)

    def normalize_checkpoint_index(self, index):
        # Released dense and packed checkpoints name the fused query and gate projection q_proj.
        index = rename_checkpoint_keys(
            index, lambda name: name.replace(".self_attn.q_proj.", ".self_attn.q_gate_proj."), "MiniCPM5 MoE",
        )
        return super().normalize_checkpoint_index(index)
