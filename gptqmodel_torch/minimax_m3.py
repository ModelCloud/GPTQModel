# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone MiniMax M3 text decoding and release checkpoint views."""

import torch
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, rename_checkpoint_prefixes, split_checkpoint_rows
from .grouped_expert_config import _TEXT_TYPE, minimax_m3_text_config
from .grouped_expert_config import m3_release_text_config as m3_release_text_config
from .llama import _MLP, _Layer, _rotary, _StandaloneDecoder
from .llama_layers import GatedMLP, swiglu_oai
from .minimax_m3_attention import MiniMaxM3Cache, MiniMaxM3IndexedAttention, _MiniMaxM3Attention
from .mixtral import SparseExpertMLP, apply_experts, biased_sigmoid_route, normalize_expert_index
from .qwen_delta import OffsetRMSNorm


def m3_release_text_index(index):
    visual = ("vision_tower.", "multi_modal_projector.", "patch_merge_mlp.", "model.vision_tower.",
              "model.multi_modal_projector.", "model.patch_merge_mlp.")
    text = CheckpointIndexView({key: ref for key, ref in index.refs.items() if not key.startswith(visual)})
    return rename_checkpoint_prefixes(
        text, (("language_model.", ""), ("model.language_model.", "model.")), "MiniMax M3 text",
    )


class _MLPWithSwiGLU(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.alpha = config["swiglu_alpha"]
        self.limit = config["swiglu_limit"]

    def forward(self, x, activation=None):
        if activation is not None:
            return GatedMLP.forward(self, x, activation)
        return self.down_proj(swiglu_oai(self.gate_proj(x), self.up_proj(x), self.alpha, self.limit))


class _Experts(SparseExpertMLP):
    expert_class = _MLPWithSwiGLU

    def __init__(self, config, group):
        super().__init__(config, group)
        self.gate.register_buffer("e_score_correction_bias", self.gate.weight.new_zeros(config["num_local_experts"]))
        self.shared_experts = _MLPWithSwiGLU({**config, "intermediate_size": config["shared_intermediate_size"]}, group)
        self.scaling = config["routed_scaling_factor"]

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        with torch.autocast(tokens.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.gate.weight)
        weights, experts = biased_sigmoid_route(logits, self.gate.e_score_correction_bias, self.top_k)
        routed = apply_experts(tokens, self.experts, experts, weights)
        return (self.shared_experts(tokens) + self.scaling * routed).reshape_as(hidden)


class _TextLayer(_Layer):
    norm_class = OffsetRMSNorm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        indexed = config["layer_types"][index] == "indexed_attention"
        self.attention_class = MiniMaxM3IndexedAttention if indexed else _MiniMaxM3Attention
        if config["mlp_layer_types"][index] == "sparse":
            self.mlp_class = _Experts
        else:
            self.mlp_class = _MLPWithSwiGLU
            config = {**config, "intermediate_size": config["dense_intermediate_size"]}
        super().__init__(config, index, heads, kv_heads, head_dim, group)


class StandaloneMiniMaxM3Text(_StandaloneDecoder):
    """Packed MiniMax M3 text model with full and block-sparse layers."""

    family = _TEXT_TYPE
    norm_class = OffsetRMSNorm
    layer_class = _TextLayer
    cache_class = MiniMaxM3Cache

    def __init__(self, config):
        config = minimax_m3_text_config(config)
        self.rotary_width = config["rotary_width"]
        self.keep_in_fp32 = ("e_score_correction_bias",) + tuple(
            f"model.layers.{i}.mlp.gate.weight" for i, kind in enumerate(config["mlp_layer_types"]) if kind == "sparse"
        )
        super().__init__(config)

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)

    def normalize_checkpoint_index(self, index):
        config = self.config
        index = normalize_expert_index(
            index, config["num_local_experts"], config["hidden_size"], config["intermediate_size"], "MiniMax M3",
        )

        def rename(key):
            return (key.replace(".self_attn.index_", ".self_attn.indexer.")
                    .replace(".mlp.e_score_correction_bias", ".mlp.gate.e_score_correction_bias"))

        refs = dict(rename_checkpoint_keys(index, rename, "MiniMax M3").refs)
        for i, kind in enumerate(config["mlp_layer_types"]):
            prefix = f"model.layers.{i}.mlp."
            if kind == "dense":
                inner = config["dense_intermediate_size"]
            else:
                prefix += "shared_experts."
                inner = config["shared_intermediate_size"]
            targets = tuple((prefix + name + ".weight", inner) for name in ("gate_proj", "up_proj"))
            split_checkpoint_rows(refs, prefix + "gate_up_proj.weight", targets, (config["hidden_size"],))
        return CheckpointIndexView(refs)
