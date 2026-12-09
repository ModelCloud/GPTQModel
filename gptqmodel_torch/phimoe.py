# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed PhiMoE and GRIN-MoE causal decoders with sequential SparseMixer routing."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import eager_gqa
from .llama import _W1W3W2MLP, _Attention, _Layer, _positive_float, _positive_int, _StandaloneDecoder
from .mixtral import SparseExpertMLP, normalize_expert_index
from .phimoe_ops import longrope_tables, sparsemixer


def _validate_sparsemixer(config):
    experts = _positive_int(config["num_local_experts"], "num_local_experts")
    top_k = _positive_int(config["num_experts_per_tok"], "num_experts_per_tok")
    if top_k > experts:
        raise ValueError("num_experts_per_tok exceeds num_local_experts")
    jitter = config["router_jitter_noise"]
    if type(jitter) not in (int, float) or not math.isfinite(jitter) or jitter < 0:
        raise ValueError("router_jitter_noise must be a finite nonnegative number")
    return top_k


class _SparseMixerExperts(SparseExpertMLP):
    router_name = "router"

    def __init__(self, config, group):
        super().__init__(config, group)
        self.jitter = config["router_jitter_noise"]
        if config.get("hidden_act") == "gelu":
            for expert in self.experts:
                expert.activation = F.gelu

    def route(self, logits):
        return sparsemixer(logits, self.jitter, False, self.top_k)


class _SparseMixerAttention(_Attention):
    def attend(self, q, k, v, mask):
        # SparseMixer makes discrete decisions at the jitter cutoff. Match
        # the native eager oracle's FP16 attention rounding before routing.
        if mask is None and q.size(-2) > 1:
            mask = torch.ones(q.size(-2), k.size(-2), dtype=torch.bool, device=q.device).tril()
        if mask is not None and mask.dtype == torch.bool:
            mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill(~mask, torch.finfo(q.dtype).min)
        context, _ = eager_gqa(q, k, v, mask, self.head_dim**-0.5, self.repeats, 0.0, False)
        return context.transpose(1, 2)


class _SparseMixerLayer(_Layer):
    attention_class = _SparseMixerAttention
    norm_class = nn.LayerNorm
    mlp_class = _SparseMixerExperts


class StandalonePhimoe(_StandaloneDecoder):
    family = "phimoe"
    layer_class = _SparseMixerLayer
    norm_class = nn.LayerNorm

    def __init__(self, config):
        config = {
            "hidden_size": 4096,
            "intermediate_size": 6400,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 32064,
            "rms_norm_eps": 1e-5,
            "num_experts_per_tok": 2,
            "num_local_experts": 16,
            "router_jitter_noise": 0.01,
            "rope_theta": 1000000.0,
            **config,
        }
        if config.get("hidden_act", "silu") not in ("silu", "gelu"):
            raise ValueError("PhiMoE supports SiLU and GELU experts")
        _validate_sparsemixer(config)
        if type(config.get("lm_head_bias", False)) is not bool or config.get("mlp_bias"):
            raise ValueError("Expected a boolean lm_head_bias and bias-free PhiMoE experts")
        params = config.get("rope_parameters") or config.get("rope_scaling") or {}
        if not isinstance(params, dict):
            raise ValueError("Expected a PhiMoE rotary configuration")
        kind = params.get("rope_type", params.get("type", "default"))
        if kind not in ("default", "longrope"):
            raise ValueError(f"Unsupported PhiMoE rotary type {kind!r}")
        self.longrope = kind == "longrope"
        settings = config
        if self.longrope:
            allowed = {
                "type",
                "rope_type",
                "rope_theta",
                "factor",
                "attention_factor",
                "partial_rotary_factor",
                "original_max_position_embeddings",
                "short_mscale",
                "long_mscale",
                "short_factor",
                "long_factor",
            }
            if params.keys() - allowed or params.get("type", kind) != kind:
                raise ValueError("Unexpected PhiMoE LongRoPE parameters")
            settings = {
                **config,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": params.get("rope_theta", config["rope_theta"]),
                },
            }
            if params.get("partial_rotary_factor", 1.0) != 1.0:
                raise ValueError("PhiMoE requires full-head rotary embeddings")
            self.original_length = _positive_int(
                params.get("original_max_position_embeddings"), "original_max_position_embeddings"
            )
            self.short_scale = _positive_float(params.get("short_mscale"), "short_mscale")
            self.long_scale = _positive_float(params.get("long_mscale"), "long_mscale")
        # The released Phi-3.5-MoE config uses the original architecture capitalization.
        if settings.get("architectures") == ["PhiMoEForCausalLM"]:
            settings = {**settings, "architectures": ["PhimoeForCausalLM"]}
        super().__init__(settings)
        self.config = config
        if self.longrope:
            for name in ("short_factor", "long_factor"):
                factors = params.get(name)
                if not isinstance(factors, (tuple, list)) or len(factors) != self.head_dim // 2:
                    raise ValueError(f"{name} requires one value per rotary frequency")
                for factor in factors:
                    _positive_float(factor, name)
            self.short_factor = tuple(params["short_factor"])
        if config.get("lm_head_bias"):
            self.lm_head.bias = nn.Parameter(self.lm_head.weight.new_zeros(config["vocab_size"]))

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_embeddings_for_step(position_ids, dtype, None)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        if not self.longrope:
            return super().rotary_embeddings(position_ids, dtype)
        powers = torch.arange(0, self.head_dim, 2, device=position_ids.device).float() / self.head_dim
        factors = torch.tensor(self.short_factor, dtype=torch.float32, device=position_ids.device)
        inverse = 1.0 / (factors * self.rope["theta"] ** powers)
        cos, sin = longrope_tables(
            position_ids,
            inverse,
            dtype,
            self.original_length,
            self.short_scale,
            self.long_scale,
            independent_rows=getattr(cache, "is_paged_dispatch_cache", False),
        )
        return cos.unsqueeze(1), sin.unsqueeze(1)

    def continuous_dispatch(self, **kwargs):
        dispatch = super().continuous_dispatch(**kwargs)
        if self.longrope:
            dispatch.full_prefill = True
        return dispatch

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["num_local_experts"],
            self.config["hidden_size"],
            self.config["intermediate_size"],
            "Phimoe",
        )


class _GrinMoeExperts(_SparseMixerExperts):
    router_name = "gate"
    expert_class = _W1W3W2MLP


class _GrinMoeLayer(_SparseMixerLayer):
    mlp_name = "block_sparse_moe"
    mlp_class = _GrinMoeExperts


class StandaloneGrinMoe(_StandaloneDecoder):
    family = "grinmoe"
    layer_class = _GrinMoeLayer
    norm_class = nn.LayerNorm

    def __init__(self, config):
        config = {
            "num_local_experts": 16, "num_experts_per_tok": 2, "num_key_value_heads": 8,
            "rms_norm_eps": 1e-5, "rope_theta": 1000000.0, "router_jitter_noise": 0.01,
            **config,
        }
        if config.get("architectures") == ["GRIN-MoE"]:
            config["architectures"] = ["GRINMoEForCausalLM"]
        if _validate_sparsemixer(config) != 2:
            raise ValueError("GRIN-MoE requires top-2 routing and at least two experts")
        if type(config.get("lm_head_bias", False)) is not bool or config.get("mlp_bias"):
            raise ValueError("Expected a boolean lm_head_bias and bias-free GRIN-MoE experts")
        if config.get("rope_scaling") or config.get("rope_parameters"):
            raise ValueError("GRIN-MoE uses unscaled rotary embeddings with rope_theta")
        window = config.get("sliding_window")
        if window is not None and (type(window) is not int or window < 0):
            raise ValueError("sliding_window must be a nonnegative integer")
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        if config.get("layer_types") not in (None, ["full_attention"] * count):
            raise ValueError("GRIN-MoE requires a uniform attention schedule")
        # The published eager route counts preceding keys. The shared cache
        # counts the query itself in its retained window.
        super().__init__({
            **config, "layer_types": None, "sliding_window": None if window is None else window + 1,
        })
        self.config = config
        if config.get("lm_head_bias"):
            self.lm_head.bias = nn.Parameter(self.lm_head.weight.new_zeros(config["vocab_size"]))

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()
