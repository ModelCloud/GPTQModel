# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-OSS decoding with learned attention sinks and clamped sparse experts."""

import torch
from torch import nn

from .attention import eager_gqa
from .gpt_oss_checkpoint import normalize_expert_banks
from .llama import _Attention, _Layer, _positive_float, _positive_int, _RMSNorm, _StandaloneDecoder, packed_linear
from .mixtral import apply_experts
from .mx import E8M0Linear
from .nn import rms_norm


def is_native_gpt_oss(config):
    quant = config.get("quantization_config")
    return config.get("model_type") == "gpt_oss" and isinstance(quant, dict) and quant.get("quant_method") == "mxfp4"


class _GptOssRMSNorm(_RMSNorm):
    def forward(self, x):
        return (rms_norm(x.float(), self.eps) * self.weight).to(x.dtype)


class _GptOssAttention(_Attention):
    score_dtype = None

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.sinks = nn.Parameter(torch.empty(heads))
        self.scale = head_dim**-0.5

    def attend(self, query, key, value, mask):
        context, _ = eager_gqa(
            query, key, value, mask, self.scale, self.repeats, 0.0, False,
            sinks=self.sinks, causal=True, normalize_sink_weights=True, score_dtype=self.score_dtype,
        )
        return context.transpose(1, 2)


class _GptOssExpert(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        self.alpha = config["swiglu_alpha"]
        self.limit = config["swiglu_limit"]
        self.native = is_native_gpt_oss(config)
        width, inner = config["hidden_size"], config["intermediate_size"]
        if self.native:
            self.gate_up_proj = E8M0Linear(width, 2 * inner)
            self.down_proj = E8M0Linear(inner, width)
        else:
            self.gate_proj = packed_linear(config, width, inner, group, True)
            self.up_proj = packed_linear(config, width, inner, group, True)
            self.down_proj = packed_linear(config, inner, width, group, True)

    def forward(self, tokens):
        if self.native:
            gate, up = self.gate_up_proj(tokens).unflatten(-1, (-1, 2)).unbind(-1)
        else:
            gate, up = self.gate_proj(tokens), self.up_proj(tokens)
        gate = gate.clamp_max(self.limit)
        up = up.clamp(-self.limit, self.limit)
        return self.down_proj((gate * (gate * self.alpha).sigmoid()) * (up + 1))


class _GptOssMLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        count = config["num_local_experts"]
        self.top_k = config["num_experts_per_tok"]
        self.router = nn.Linear(config["hidden_size"], count, bias=True)
        self.experts = nn.ModuleList(_GptOssExpert(config, group) for _ in range(count))

    def route(self, tokens):
        logits = self.router(tokens)
        experts = logits.argsort(dim=-1, descending=True, stable=True)[..., :self.top_k]
        return logits.gather(-1, experts).softmax(-1), experts

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, experts = self.route(tokens)
        return apply_experts(tokens, self.experts, experts, weights, reduction="dot").reshape_as(hidden)


class _GptOssLayer(_Layer):
    attention_class = _GptOssAttention
    mlp_class = _GptOssMLP
    norm_class = _GptOssRMSNorm


class StandaloneGptOss(_StandaloneDecoder):
    family = "gpt_oss"
    layer_class = _GptOssLayer
    norm_class = _GptOssRMSNorm
    preserve_packed_bias_dtype = True

    def __init__(self, config):
        config = {
            "attention_bias": True, "head_dim": 64, "num_attention_heads": 64, "num_key_value_heads": 8,
            "num_local_experts": 128, "rms_norm_eps": 1e-5, "rope_theta": 150000.0, "sliding_window": 128,
            "swiglu_alpha": 1.702, "swiglu_limit": 7.0, "tie_word_embeddings": False, **config,
        }
        count = _positive_int(config["num_local_experts"], "num_local_experts")
        top_k = _positive_int(config.setdefault("num_experts_per_tok", config.get("experts_per_token", 4)), "num_experts_per_tok")
        if top_k > count or config.get("experts_per_token", top_k) != top_k:
            raise ValueError("GPT-OSS must declare a consistent expert count per token")
        layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        if config.get("layer_types") is None:
            config["layer_types"] = ["full_attention" if i % 2 else "sliding_attention" for i in range(layers)]
        for name in ("swiglu_alpha", "swiglu_limit"):
            config[name] = _positive_float(config[name], name)
        if not config.get("rope_parameters") and not config.get("rope_scaling"):
            config["rope_parameters"] = {
                "rope_type": "yarn", "factor": 32.0, "truncate": False,
                "original_max_position_embeddings": config.get("initial_context_length", 4096),
            }
        self.has_native_packed_weights = self.dense_projections = is_native_gpt_oss(config)
        super().__init__(config)

    def normalize_checkpoint_index(self, index):
        return normalize_expert_banks(index, self.config, native=self.has_native_packed_weights)
