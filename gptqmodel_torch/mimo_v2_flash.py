# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared MiMo V2 text decoding and the Flash split-projection layout."""

import torch
from torch import nn

from .attention import bounded_math_attention
from .checkpoint import CheckpointIndexView, rename_checkpoint_keys
from .decoder_variants import LayerRotaryEmbedding, _PartialRotaryAttention
from .deepseek import _fp32_router_keys, _GroupedExpertDecoder, _RoutedMLP
from .llama import _FixedRowRMSNorm, _Layer
from .mimo_v2_config import mimo_v2_config
from .mla import deepseek_v3_topk
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection


class _MiMoV2Attention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        self.kind = config["layer_types"][index]
        sliding = self.kind == "sliding_attention"
        projection = config[self.kind]
        super().__init__(config, index, projection.attention_heads, projection.key_value_heads, projection.head_dim,
                         group, value_head_dim=projection.value_dim)
        sink = config["add_swa_attention_sink_bias" if sliding else "add_full_attention_sink_bias"]
        self.attention_sink_bias = nn.Parameter(torch.zeros(projection.attention_heads)) if sink else None
        self.value_scale = config["attention_value_scale"]
        self.scale = projection.head_dim**-0.5

    def project_qkv(self, hidden):
        q, k, v = super().project_qkv(hidden)
        return q, k, v if self.value_scale is None else v * self.value_scale

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations[self.kind])

    def attend(self, q, k, v, mask):
        if self.attention_sink_bias is not None or q.dtype in (torch.float16, torch.bfloat16):
            return bounded_math_attention(q, k, v, mask, self.scale, sinks=self.attention_sink_bias)
        return super().attend(q, k, v, mask)


class _MiMoV2Experts(_RoutedMLP):
    wide_expert_sum = True

    def router_logits(self, tokens):
        return fixed_row_projection(tokens, super().router_logits, CUDA_PROJECTION_TILE_ROWS)

    def route(self, logits):
        config = self.config
        top_k = config["experts_per_token"]
        return deepseek_v3_topk(
            logits, self.gate.e_score_correction_bias, config["n_group"], config["topk_group"], top_k,
            top_k > 1 and config["norm_topk_prob"], config["routed_scaling_factor"],
            stable=True, inactive_score=float("-inf"),
        )


class _MiMoV2Layer(_Layer):
    attention_class = _MiMoV2Attention
    norm_class = _FixedRowRMSNorm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        experts = _MiMoV2Experts if config["mlp_layer_types"][index] == "sparse" else None
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=experts)


class _MiMoV2TextDecoder(_GroupedExpertDecoder):
    normalize_config = staticmethod(mimo_v2_config)
    layer_class = _MiMoV2Layer
    norm_class = _FixedRowRMSNorm

    def __init__(self, config):
        settings = self.normalize_config(config)
        rotary = settings["rope_parameters"]
        super().__init__(dict(settings, rope_parameters=None))
        self.config["rope_parameters"] = rotary
        self.rotary = LayerRotaryEmbedding(
            settings, {kind: settings[kind].head_dim for kind in set(settings["layer_types"])},
            rotary, default_factor=0.334,
        )
        self.keep_in_fp32 = _fp32_router_keys(self)

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary(position_ids, dtype)

    def initialize_runtime_buffers(self, device):
        self.rotary.initialize_runtime_buffers(device)

    def project_logits(self, hidden):
        return fixed_row_projection(hidden, self.lm_head, CUDA_PROJECTION_TILE_ROWS)

    def normalize_checkpoint_index(self, index):
        if any(name.startswith("model.mtp.") for name in index.refs):
            index = CheckpointIndexView({name: ref for name, ref in index.refs.items() if not name.startswith("model.mtp.")})
        index = rename_checkpoint_keys(
            index, lambda name: name.removesuffix("sinks") + "attention_sink_bias" if name.endswith(".self_attn.sinks") else name,
            self.family,
        )
        return super().normalize_checkpoint_index(index)


class StandaloneMiMoV2Flash(_MiMoV2TextDecoder):
    family = "mimo_v2_flash"

    def __init__(self, config):
        super().__init__(config)
        # Each full-attention key head starts its own FP8 row-block grid.
        self.fp8_row_segments = {
            f"model.layers.{index}.self_attn.k_proj.weight": layer.self_attn.head_dim
            for index, layer in enumerate(self.model.layers) if layer.self_attn.kind == "full_attention"
        }
