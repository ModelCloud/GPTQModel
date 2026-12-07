# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed XVERSE decoders with their checkpoint-owned rotary frequencies."""

import torch
from torch import nn

from .llama import (
    _MLP,
    _Attention,
    _dynamic_ntk_frequencies,
    _Layer,
    _positive_float,
    _positive_int,
    _StandaloneDecoder,
)
from .mixtral import SparseExpertMLP
from .nn import rotary_cos_sin
from .olmo2 import _Olmo2Norm


class _XverseAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.rotary_emb = nn.Module()
        if config["xverse_rope_persistent"]:
            self.rotary_emb.register_buffer("inv_freq", torch.empty(head_dim // 2, dtype=torch.float32))

    def position_qk(self, q, k, rotations):
        positions, default, extended, use_extended = rotations
        inverse = getattr(self.rotary_emb, "inv_freq", default)
        if extended is not None:
            inverse = torch.where(use_extended, extended, inverse)
        cos, sin = rotary_cos_sin(positions, inverse, q.dtype)
        return super().position_qk(q, k, (cos.unsqueeze(1), sin.unsqueeze(1)))


class _XverseExperts(SparseExpertMLP):
    router_name = "router"

    def __init__(self, config, group):
        super().__init__(config, group, renormalize=False, stable_routing=False)
        shared = config.get("num_shared_experts")
        if shared is not None:
            self.shared_experts = _MLP({**config, "intermediate_size": shared * config["intermediate_size"]}, group)

    def router_logits(self, tokens):
        return self.router(tokens.float())

    def route(self, logits):
        weights, experts = super().route(logits)
        return weights / (weights.sum(dim=-1, keepdim=True) + 1e-6), experts

    def forward(self, hidden):
        routed = super().forward(hidden)
        shared = getattr(self, "shared_experts", None)
        return routed if shared is None else routed + shared(hidden)


class _XverseLayer(_Layer):
    attention_class = _XverseAttention
    norm_class = _Olmo2Norm


class _XverseMoeLayer(_Layer):
    attention_class = _XverseAttention
    mlp_class = _XverseExperts


class StandaloneXverse(_StandaloneDecoder):
    family = "xverse"

    @classmethod
    def from_dense_index(cls, config, index):
        persistent = config.get("xverse_rope_persistent")
        if persistent is None:
            persistent = any(key.endswith(".self_attn.rotary_emb.inv_freq") for key in index.keys())
        return cls({**config, "xverse_rope_persistent": persistent})

    from_packed_index = from_dense_index

    def __init__(self, config):
        count = config.get("num_experts", 0)
        if type(count) is not int or count < 0:
            raise ValueError("num_experts must be a nonnegative integer")
        top_k = config.get("moe_top_k", 6)
        if count and _positive_int(top_k, "moe_top_k") > count:
            raise ValueError("moe_top_k exceeds num_experts")
        shared = config.get("num_shared_experts")
        if shared is not None:
            _positive_int(shared, "num_shared_experts")
            if not count:
                raise ValueError("Shared XVERSE experts require routed experts")
        if config.get("sliding_window") is not None or config.get("mlp_bias"):
            raise ValueError("XVERSE requires full attention and bias-free feedforward projections")

        self.original_length = _positive_int(config.get("max_position_embeddings", 8192), "max_position_embeddings")
        policy = config.get("xverse_rope_type")
        if policy is None:
            old_256k = not count and self.original_length == 32768 and config.get("max_tokenizer_truncation") == 262144
            policy = "dynamic_256k" if old_256k else "default"
        if policy not in ("default", "dynamic_256k") or (count and policy == "dynamic_256k"):
            raise ValueError("Unsupported XVERSE rotary policy")
        self.dispatch_full_prefill = policy == "dynamic_256k"
        rope = config.get("rope_parameters")
        if rope is None:
            rope = config.get("rope_scaling")
        if rope is None:
            rope = {}
        if not isinstance(rope, dict) or rope.keys() - {"rope_type", "type", "rope_theta", "factor"}:
            raise ValueError("Unsupported XVERSE rotary parameters")
        kind = rope.get("rope_type", rope.get("type", "default"))
        if rope.get("type", kind) != kind or kind not in ("default", "linear") or (kind == "linear" and not count):
            raise ValueError("XVERSE standalone supports default rotary and linear scaling for MoE")
        self.rope_factor = 1.0
        if kind == "linear":
            self.rope_factor = _positive_float(rope.get("factor"), "factor")
            if self.rope_factor <= 1:
                raise ValueError("XVERSE linear scaling requires factor > 1")
        default_theta = 500000.0 if self.dispatch_full_prefill else 10000.0
        legacy_theta = config.get("rope_theta")
        theta = rope.get("rope_theta", default_theta if legacy_theta is None else legacy_theta)
        persistent = config.get("xverse_rope_persistent")
        if persistent is None:
            persistent = not count
        if type(persistent) is not bool:
            raise ValueError("xverse_rope_persistent must be a boolean")
        self.packed_config = {**config, "xverse_rope_persistent": persistent}
        settings = {
            **self.packed_config, "num_local_experts": count, "num_experts_per_tok": top_k,
            "rope_parameters": {"rope_type": "default", "rope_theta": theta},
        }
        if count and config.get("architectures") == ["XverseMoeForCausalLM"]:
            settings["architectures"] = ["XverseForCausalLM"]
        self.layer_class = _XverseMoeLayer if count else _XverseLayer
        self.norm_class = self.layer_class.norm_class
        super().__init__(settings)
        if self.head_dim * settings["num_attention_heads"] != settings["hidden_size"]:
            raise ValueError("XVERSE head dimensions must cover hidden_size")
        if self.dispatch_full_prefill and self.head_dim <= 2:
            raise ValueError("XVERSE 256K requires a head dimension greater than two")
        router_keys = (f"model.layers.{i}.mlp.router.weight" for i in range(len(self.layer_windows))) if count else ()
        self.keep_in_fp32 = ("inv_freq", *router_keys)

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_embeddings_for_step(position_ids, dtype, None)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        theta = self.rope["theta"]
        exponent = torch.arange(0, self.head_dim, 2, device=position_ids.device, dtype=torch.float32) / self.head_dim
        inverse = (theta ** exponent).reciprocal()
        positions = position_ids if self.rope_factor == 1 else position_ids.float() / self.rope_factor
        if not self.dispatch_full_prefill:
            return positions, inverse, None, None

        # XVERSE 256K scales the current step from its physical KV length.
        # Each request keeps keys rotated when they were written.
        width = position_ids.size(-1)
        if getattr(cache, "is_paged_dispatch_cache", False):
            length = torch.tensor([req.position + width for req in cache.requests], device=position_ids.device)
            length = length[:, None, None]
        else:
            past = 0 if cache is None else cache.get_seq_length()
            length = torch.as_tensor(past + width, device=position_ids.device)
        extended = _dynamic_ntk_frequencies(positions, self.head_dim, theta, 2.0, self.original_length, length)
        return positions, inverse, extended, length > self.original_length

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()
