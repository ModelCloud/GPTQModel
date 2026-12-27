# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Bailing MoE with fused grouped-query projections and sparse experts."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import eager_gqa
from .bailing_config import _validate_routing
from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .llama import _MLP, _Layer, _positive_int, _rotary, _StandaloneDecoder, packed_linear
from .mixtral import apply_experts, normalize_expert_index
from .mla import deepseek_v3_topk
from .model_config import rotary_parameters
from .nn import softmax_expert_topk


class _PackedGroupedAttention(_PartialRotaryAttention):
    output_projection_name = "out"
    q_norm_name = "query_layernorm"
    k_norm_name = "key_layernorm"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.index = index
        self.head_dim = head_dim
        self.repeats = heads // kv_heads
        self.scale = head_dim ** -0.5
        self.fused_qkv_widths = (heads * head_dim, kv_heads * head_dim, kv_heads * head_dim)
        width = config["hidden_size"]
        self.fused_qkv = packed_linear(config, width, sum(self.fused_qkv_widths), group, config["use_qkv_bias"])
        self.out = packed_linear(config, heads * head_dim, width, group, config["use_bias"])
        self.per_head_qk_norm = config["use_qk_norm"]
        if self.per_head_qk_norm:
            self._init_qk_norms(head_dim, config["rms_norm_eps"])

    def project_qkv(self, x):
        return self.fused_qkv(x).split(self.fused_qkv_widths, dim=-1)


class _BailingAttention(_PackedGroupedAttention):
    def attend(self, q, k, v, mask):
        # Preserve the released rounding of scores and probabilities in the activation dtype.
        context, _ = eager_gqa(q, k, v, mask, self.scale, self.repeats, 0.0, False, causal=True)
        return context.transpose(1, 2)


class _BailingMoE(nn.Module):
    def __init__(self, config, group, *, routed_limit=None, shared_limit=None):
        super().__init__()
        count, width = config["experts"], config["hidden_size"]
        self.router = nn.Linear(width, count, bias=False)
        self.legacy = config["legacy_gqa"]
        self.top_k = config["experts_per_token"]
        self.normalize = self.top_k > 1 and (not self.legacy or config["norm_topk_prob"])
        self.groups = config["n_group"]
        self.groups_kept = config["topk_group"]
        self.scale = config["routed_scaling_factor"]
        if not self.legacy:
            self.router.register_buffer("expert_bias", torch.zeros(count, dtype=torch.float32))
        expert = dict(config, intermediate_size=config["moe_intermediate_size"])
        self.experts = nn.ModuleList(_MLP(expert, group, post_activation_limit=routed_limit) for _ in range(count))
        shared_width = config["moe_shared_expert_intermediate_size"]
        self.shared_experts = (
            _MLP(dict(config, intermediate_size=shared_width), group, post_activation_limit=shared_limit)
            if shared_width else None
        )

    def route(self, tokens):
        if self.legacy:
            return softmax_expert_topk(self.router(tokens).float(), self.top_k, self.normalize, stable=True)
        return deepseek_v3_topk(
            F.linear(tokens.float(), self.router.weight.float()), self.router.expert_bias, self.groups,
            self.groups_kept, self.top_k, self.normalize, self.scale, stable=True, inactive_score=-torch.inf,
        )

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, experts = self.route(tokens)
        result = apply_experts(tokens, self.experts, experts, weights, accumulation_dtype=torch.float32)
        result = result.to(hidden.dtype).reshape_as(hidden)
        return result if self.shared_experts is None else result + self.shared_experts(hidden)


class _BailingLayer(_Layer):
    attention_class = _BailingAttention
    attention_name = "self_attn"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        sparse = config["experts"] is not None and index >= config["first_k_dense_replace"]
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=_BailingMoE if sparse else _MLP)


class StandaloneBailingMoe(_StandaloneDecoder):
    family = "bailing_moe"
    layer_class = _BailingLayer
    token_embedding_name = "token_embedding"
    tied_embedding_key = "model.token_embedding.weight"
    keep_in_fp32 = ("expert_bias",)

    def __init__(self, config):
        architectures = config.get("architectures")
        if architectures not in (None, [], ["BailingMoeForCausalLM"], ["BailingMoeV2ForCausalLM"], ["BailingForCausalLM"]):
            raise ValueError("Expected a Bailing causal text checkpoint")
        legacy = config.get("legacy_gqa", architectures == ["BailingMoeForCausalLM"])
        settings = {
            "key_value_heads": 4, "rms_norm_eps": 1e-6, "rope_theta": 600000,
            "experts": 256, "experts_per_token": 8, "shared_experts": 1, "moe_intermediate_size": 512,
            "first_k_dense_replace": 1, "n_group": 8, "topk_group": 4, "routed_scaling_factor": 1.0,
            "partial_rotary_factor": 1.0 if legacy else 0.5, "use_qk_norm": not legacy,
            "use_qkv_bias": False, "use_bias": False, "norm_head": False, "norm_topk_prob": True,
            **config, "architectures": None, "legacy_gqa": legacy,
        }
        if any(settings.get(key) for key in ("mlp_bias", "norm_softmax", "nextn_predict_layers", "using_split_qkv_in_self_attention")) or (
            settings.get("q_lora_rank") is not None or settings.get("sliding_window") is not None
            or not settings.get("use_rmsnorm", True)
        ):
            raise ValueError("Expected a standard Bailing GQA decoder without auxiliary prediction layers")
        if not all(type(settings[key]) is bool for key in (
            "legacy_gqa", "use_qkv_bias", "use_bias", "use_qk_norm", "norm_head", "norm_topk_prob",
        )):
            raise ValueError("Bailing architecture flags must be booleans")
        dense = settings["first_k_dense_replace"]
        if type(dense) is not int or dense < 0:
            raise ValueError("first_k_dense_replace must be a nonnegative integer")
        if settings["experts"] is not None and dense < _positive_int(settings.get("layers_hidden"), "layers_hidden"):
            _validate_routing(settings)
        super().__init__(settings)
        if self.rope["type"] != "default":
            raise ValueError("Bailing GQA supports standard rotary embeddings")
        self.config["architectures"] = architectures
        self.rotary_width = _partial_rotary_width(settings, self.head_dim, 1.0)
        rotary_width = settings.get("rotary_dim")
        if rotary_width is not None:
            if type(rotary_width) is not int or not 2 <= rotary_width <= self.head_dim or rotary_width % 2:
                raise ValueError("Bailing rotary_dim must be even and between two and head_dim")
            rope = rotary_parameters(config)
            if rotary_width != self.rotary_width and any("partial_rotary_factor" in item for item in (rope, config)):
                raise ValueError("Conflicting Bailing rotary widths")
            self.rotary_width = rotary_width

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)

    def project_logits(self, hidden):
        if not self.config["norm_head"]:
            return super().project_logits(hidden).float()
        weight = F.normalize(self.lm_head.weight.float(), dim=0, eps=1e-7).to(hidden.dtype)
        return F.linear(hidden, weight).float()

    def normalize_checkpoint_index(self, index):
        config = self.config
        if config["experts"] is None or config["first_k_dense_replace"] >= config["layers_hidden"]:
            return index
        return normalize_expert_index(index, config["experts"], config["hidden_size"], config["moe_intermediate_size"], "Bailing")
