# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Bailing MoE with fused grouped-query projections and sparse experts."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import eager_gqa
from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .llama import _MLP, _Layer, _positive_int, _rotary, _StandaloneDecoder, packed_linear
from .mixtral import apply_experts, normalize_expert_index
from .mla import deepseek_v3_topk
from .nn import softmax_expert_topk


class _BailingAttention(_PartialRotaryAttention):
    output_projection_name = "dense"
    q_norm_name = "query_layernorm"
    k_norm_name = "key_layernorm"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.index = index
        self.head_dim = head_dim
        self.repeats = heads // kv_heads
        self.scale = head_dim ** -0.5
        self.qkv_widths = (heads * head_dim, kv_heads * head_dim, kv_heads * head_dim)
        width = config["hidden_size"]
        self.query_key_value = packed_linear(config, width, sum(self.qkv_widths), group, config["use_qkv_bias"])
        self.dense = packed_linear(config, heads * head_dim, width, group, config["use_bias"])
        self.per_head_qk_norm = config["use_qk_norm"]
        if self.per_head_qk_norm:
            self._init_qk_norms(head_dim, config["rms_norm_eps"])

    def project_qkv(self, x):
        return self.query_key_value(x).split(self.qkv_widths, dim=-1)

    def attend(self, q, k, v, mask):
        # Preserve the released rounding of scores and probabilities in the activation dtype.
        context, _ = eager_gqa(q, k, v, mask, self.scale, self.repeats, 0.0, False, causal=True)
        return context.transpose(1, 2)


class _BailingMoE(nn.Module):
    def __init__(self, config, group, *, routed_limit=None, shared_limit=None):
        super().__init__()
        count, width = config["num_experts"], config["hidden_size"]
        self.gate = nn.Linear(width, count, bias=False)
        self.legacy = config["legacy_gqa"]
        self.top_k = config["num_experts_per_tok"]
        self.normalize = self.top_k > 1 and (not self.legacy or config["norm_topk_prob"])
        self.groups = config["n_group"]
        self.groups_kept = config["topk_group"]
        self.scale = config["routed_scaling_factor"]
        if not self.legacy:
            self.gate.register_buffer("expert_bias", torch.zeros(count, dtype=torch.float32))
        expert = dict(config, intermediate_size=config["moe_intermediate_size"])
        self.experts = nn.ModuleList(_MLP(expert, group, post_activation_limit=routed_limit) for _ in range(count))
        shared_width = config["moe_shared_expert_intermediate_size"]
        self.shared_experts = (
            _MLP(dict(config, intermediate_size=shared_width), group, post_activation_limit=shared_limit)
            if shared_width else None
        )

    def route(self, tokens):
        if self.legacy:
            return softmax_expert_topk(self.gate(tokens).float(), self.top_k, self.normalize, stable=True)
        return deepseek_v3_topk(
            F.linear(tokens.float(), self.gate.weight.float()), self.gate.expert_bias, self.groups,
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
    attention_name = "attention"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        sparse = config["num_experts"] is not None and index >= config["first_k_dense_replace"]
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=_BailingMoE if sparse else _MLP)


class StandaloneBailingMoe(_StandaloneDecoder):
    family = "bailing_moe"
    layer_class = _BailingLayer
    token_embedding_name = "word_embeddings"
    tied_embedding_key = "model.word_embeddings.weight"
    keep_in_fp32 = ("expert_bias",)

    def __init__(self, config):
        architectures = config.get("architectures")
        if architectures not in (None, [], ["BailingMoeForCausalLM"], ["BailingMoeV2ForCausalLM"], ["BailingForCausalLM"]):
            raise ValueError("Expected a Bailing causal text checkpoint")
        legacy = config.get("legacy_gqa", architectures == ["BailingMoeForCausalLM"])
        settings = {
            "num_key_value_heads": 4, "rms_norm_eps": 1e-6, "rope_theta": 600000,
            "num_experts": 256, "num_experts_per_tok": 8, "num_shared_experts": 1, "moe_intermediate_size": 512,
            "first_k_dense_replace": 1, "n_group": 8, "topk_group": 4, "routed_scaling_factor": 1.0,
            "partial_rotary_factor": 1.0 if legacy else 0.5, "use_qk_norm": not legacy,
            "use_qkv_bias": False, "use_bias": False, "norm_head": False, "norm_topk_prob": True,
            **config, "architectures": None, "legacy_gqa": legacy,
        }
        if any(settings.get(key) for key in ("mlp_bias", "norm_softmax", "num_nextn_predict_layers", "using_split_qkv_in_self_attention")) or (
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
        if settings["num_experts"] is not None and dense < _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers"):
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
            rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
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
        if config["num_experts"] is None or config["first_k_dense_replace"] >= config["num_hidden_layers"]:
            return index
        return normalize_expert_index(index, config["num_experts"], config["hidden_size"], config["moe_intermediate_size"], "Bailing")


def _validate_routing(config):
    count = _positive_int(config["num_experts"], "num_experts")
    selected = _positive_int(config["num_experts_per_tok"], "num_experts_per_tok")
    inner = _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
    shared = config["num_shared_experts"]
    if shared is not None and (type(shared) is not int or shared < 0):
        raise ValueError("num_shared_experts must be null or a nonnegative integer")
    shared_width = (shared or 0) * inner
    if config.setdefault("moe_shared_expert_intermediate_size", shared_width) != shared_width:
        raise ValueError("Inconsistent Bailing shared expert width")
    if selected > count:
        raise ValueError("num_experts_per_tok exceeds num_experts")
    if config["legacy_gqa"]:
        return
    groups = _positive_int(config["n_group"], "n_group")
    keep = _positive_int(config["topk_group"], "topk_group")
    if count % groups or count // groups < 2 or keep > groups or selected > keep * (count // groups):
        raise ValueError("Invalid Bailing expert group sizes")
    if config.get("score_function", "sigmoid") != "sigmoid" or not config.get("moe_router_enable_expert_bias", True):
        raise ValueError("Bailing 2.0 requires sigmoid routing with correction bias")
