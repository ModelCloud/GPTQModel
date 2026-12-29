# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Flint's mixed-window, sink-aware decoder."""

import torch
from torch.nn import functional as F

from .attention import eager_gqa
from .checkpoint import rename_checkpoint_keys
from .deepseek import _DeepseekLayer
from .deepseek_config import flint_config
from .gpt_oss import _GptOssAttention
from .llama import _MLP, _StandaloneDecoder
from .llama_layers import Float32GainRMSNorm
from .mixtral import SparseExpertMLP, apply_experts, normalize_expert_index, select_expert_scores


class _FlintAttention(_GptOssAttention):
    score_dtype = torch.float32

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.use_rope = config["layer_types"][index] == "sliding_attention"

    def _init_qk_norms(self, head_dim, eps):
        self.add_module(self.q_norm_name, Float32GainRMSNorm(head_dim, eps))
        self.add_module(self.k_norm_name, Float32GainRMSNorm(head_dim, eps))

    def attend(self, query, key, value, mask):
        context, _ = eager_gqa(
            query, key, value, mask, self.scale, self.repeats, 0.0, False,
            sinks=self.sinks, causal=True, normalize_sink_weights=True,
            score_dtype=self.score_dtype, weight_dtype=value.dtype,
        )
        return context.transpose(1, 2)

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations if self.use_rope else None)


class _FlintMoE(SparseExpertMLP):
    def __init__(self, config, group):
        super().__init__(
            dict(config, local_experts=config["experts"], intermediate_size=config["moe_intermediate_size"]),
            group, renormalize=config["norm_topk_prob"],
        )
        width = config["shared_expert_intermediate_size"]
        self.shared_expert = _MLP(dict(config, intermediate_size=width), group) if width else None

    def router_logits(self, tokens):
        device_type = tokens.device.type if isinstance(tokens.device.type, str) else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            return F.linear(tokens.float(), self.router.weight.float())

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
    norm_class = Float32GainRMSNorm


class StandaloneFlint(_StandaloneDecoder):
    family = "flint"
    layer_class = _FlintLayer
    norm_class = Float32GainRMSNorm

    def __init__(self, config):
        super().__init__(flint_config(config))
        self.keep_in_fp32 = {"sinks"} | {
            f"model.layers.{i}.mlp.router.weight" for i, layer in enumerate(self.model.layers)
            if isinstance(layer.mlp, _FlintMoE)
        }

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(
            index, lambda name: name.replace(".self_attn.softmax_offset", ".self_attn.sinks")
            if name.endswith(".self_attn.softmax_offset") else name, "Flint",
        )
        config = self.config
        return normalize_expert_index(
            index, config["experts"], config["hidden_size"], config["moe_intermediate_size"], "Flint",
        )
