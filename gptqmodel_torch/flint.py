# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Flint's mixed-window, sink-aware decoder."""

import torch
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys
from .deepseek import _DeepseekLayer
from .deepseek_config import expert_layer_config
from .gpt_oss import _GptOssAttention
from .llama import _MLP, _positive_int, _StandaloneDecoder
from .mixtral import SparseExpertMLP, apply_experts, normalize_expert_index, select_expert_scores


class _FlintAttention(_GptOssAttention):
    score_dtype = torch.float32

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.use_rope = config["layer_types"][index] == "sliding_attention"

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations if self.use_rope else None)


class _FlintMoE(SparseExpertMLP):
    def __init__(self, config, group):
        super().__init__(
            dict(config, num_local_experts=config["num_experts"], intermediate_size=config["moe_intermediate_size"]),
            group, renormalize=config["norm_topk_prob"],
        )
        width = config["shared_expert_intermediate_size"]
        self.shared_expert = _MLP(dict(config, intermediate_size=width), group) if width else None

    def router_logits(self, tokens):
        return F.linear(tokens.float(), self.gate.weight.float())

    def route(self, logits):
        return select_expert_scores(logits.sigmoid(), None, self.top_k, normalize=self.renormalize)

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, experts = self.route(self.router_logits(tokens))
        output = apply_experts(tokens, self.experts, experts, weights).reshape_as(hidden)
        return output if self.shared_expert is None else output + self.shared_expert(hidden)


class _FlintLayer(_DeepseekLayer):
    attention_class = _FlintAttention
    routed_mlp_class = _FlintMoE


class StandaloneFlint(_StandaloneDecoder):
    family = "flint"
    layer_class = _FlintLayer

    def __init__(self, config):
        settings = {
            "vocab_size": 150144, "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 49, "num_attention_heads": 32, "num_key_value_heads": 4,
            "head_dim": 128, "sliding_window": 513, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 1024, "num_experts": 256, "num_experts_per_tok": 6,
            "norm_topk_prob": True, "decoder_sparse_step": 1, "tie_word_embeddings": False,
            **config,
        }
        layers = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        if settings.get("layer_types") is None:
            settings["layer_types"] = [
                "full_attention" if index < 2 or index % 4 == 1 or index == layers - 1 else "sliding_attention"
                for index in range(layers)
            ]
        full = [i for i, kind in enumerate(settings["layer_types"]) if kind == "full_attention"]
        if (
            settings.get("router_score_function", "sigmoid") != "sigmoid"
            or settings.get("softmax_type", "learnable") != "learnable"
            or settings.get("no_rope_layer_indices", full) != full
            or settings.get("use_sliding_window", True) is not True
        ):
            raise ValueError("Unsupported Flint routing, RoPE or attention sink configuration")
        dense = settings.get("mlp_only_layers")
        if dense is None:
            dense = list(range(min(2, layers)))
        if not isinstance(dense, (list, tuple)) or any(type(index) is not int or not 0 <= index < layers for index in dense):
            raise ValueError("Flint mlp_only_layers must contain valid layer indices")
        count = _positive_int(settings["num_experts"], "num_experts")
        if _positive_int(settings["num_experts_per_tok"], "num_experts_per_tok") > count:
            raise ValueError("Flint num_experts_per_tok exceeds num_experts")
        step = _positive_int(settings["decoder_sparse_step"], "decoder_sparse_step")
        shared = settings["shared_expert_intermediate_size"]
        if type(shared) is not int or shared < 0 or type(settings["norm_topk_prob"]) is not bool:
            raise ValueError("Invalid Flint shared expert width or router normalization")
        settings.update(
            n_routed_experts=count,
            mlp_layer_types=["dense" if i in dense or (i + 1) % step else "sparse" for i in range(layers)],
        )
        super().__init__(expert_layer_config(settings))
        self.keep_in_fp32 = {"sinks"} | {
            f"model.layers.{i}.mlp.gate.weight" for i, layer in enumerate(self.model.layers)
            if isinstance(layer.mlp, _FlintMoE)
        }

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(
            index, lambda name: name.replace(".self_attn.softmax_offset", ".self_attn.sinks")
            if name.endswith(".self_attn.softmax_offset") else name, "Flint",
        )
        config = self.config
        return normalize_expert_index(
            index, config["num_experts"], config["hidden_size"], config["moe_intermediate_size"], "Flint",
        )
