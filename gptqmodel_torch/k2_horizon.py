# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""IFM K2-Horizon decoders with grouped norms and routed attention values."""

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .attention import BoundedMathAttention
from .llama import (
    _MLP,
    CUDA_PROJECTION_TILE_ROWS,
    _Attention,
    _Layer,
    _positive_float,
    _positive_int,
    _rotary_inv_freq,
    _StandaloneDecoder,
    packed_linear,
)
from .mixtral import apply_experts, normalize_expert_index, select_expert_scores
from .nn import apply_rotary, fixed_row_projection, rms_norm, rotary_cos_sin


class _GroupedRMSNorm(nn.Module):
    def __init__(self, width, eps, *, groups=1):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.groups = groups
        self.eps = eps

    def forward(self, x):
        def normalize(rows):
            groups = rows.float().unflatten(-1, (self.groups, -1))
            return (rms_norm(groups, self.eps).flatten(-2) * self.weight).to(rows.dtype)

        return fixed_row_projection(x, normalize, CUDA_PROJECTION_TILE_ROWS)


def calc_router_weights(router_logits, router_bias, score_func, top_k, scaling_factor, *, normalize=None):
    """Use bias only for ranking. MoVA normalizes multi-route values, MLPs follow config."""
    logits = router_logits.float()
    if score_func == "sigmoid":
        scores = logits.sigmoid()
    elif score_func == "softmax":
        scores = logits.softmax(dim=-1)
    else:
        raise ValueError(f"Unsupported router score function: {score_func}")
    weights, selected = select_expert_scores(
        scores, router_bias, top_k, normalize=top_k > 1 if normalize is None else normalize
    )
    if scaling_factor is not None:
        weights = weights * scaling_factor
    return weights, selected


def _route(tokens, router, config, top_k, *, normalize):
    logits = fixed_row_projection(tokens, partial(F.linear, weight=router.weight), CUDA_PROJECTION_TILE_ROWS)
    weights, selected = calc_router_weights(
        logits, router.bias, config["router_score_func"], top_k, config["router_scaling_factor"], normalize=normalize
    )
    return weights.to(tokens.dtype), selected


class _HorizonAttention(BoundedMathAttention, _Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.rope_width = config["rope_head_dim"]
        self.gate_func = config["attention_gate_func"]
        self.query_key_norm = config["query_key_norm"]
        if self.query_key_norm:
            eps = config.get("rms_norm_eps", 1e-6)
            self.q_norm = _GroupedRMSNorm(heads * head_dim, eps, groups=heads)
            self.k_norm = _GroupedRMSNorm(kv_heads * head_dim, eps, groups=kv_heads)
        if self.gate_func is not None:
            self.gate = packed_linear(config, config["hidden_size"], heads * head_dim, group, False)

    def values(self, hidden):
        return self.v(hidden)

    def project_qkv(self, x):
        query, key = self.q(x), self.k(x)
        if self.query_key_norm:
            query, key = self.q_norm(query), self.k_norm(key)
        return query, key, self.values(x)

    def position_qk(self, q, k, rotations):
        if self.rope_width == self.head_dim:
            return super().position_qk(q, k, rotations)
        # Checkpoints store all left channels followed by all right channels.
        # Only the first pair positions in each half receive rotary embeddings.
        width = self.rope_width // 2

        def rotate(x):
            left, right = x.chunk(2, dim=-1)
            first, second = apply_rotary(torch.cat((left[..., :width], right[..., :width]), -1), *rotations).chunk(2, -1)
            return torch.cat((first, left[..., width:], second, right[..., width:]), -1)

        return rotate(q), rotate(k)

    def attention_context(self, x, q, k, v, mask):
        context = super().attention_context(x, q, k, v, mask)
        if self.gate_func is None:
            return context
        gate = self.gate(x).reshape(*x.shape[:2], -1, self.head_dim).transpose(1, 2)
        if self.gate_func == "silu":
            return context * F.silu(gate)
        return context * F.softplus(gate, beta=math.log(2))


class _RoutedValueAttention(_HorizonAttention):
    dense_values = False

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        count = config["mova_num_experts"]
        self.config = config
        self.top_k = config["mova_num_experts_per_tok"]
        hidden = config["hidden_size"]
        self.value_width = kv_heads * head_dim
        self.v_router = nn.Linear(hidden, count, bias=config["moe_gate_bias"])
        self.v_experts = nn.ModuleList(packed_linear(config, hidden, self.value_width, group, False) for _ in range(count))

    def values(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, selected = _route(tokens, self.v_router, self.config, self.top_k, normalize=self.top_k > 1)
        values = apply_experts(tokens, self.v_experts, selected, weights, output_width=self.value_width, activation=F.silu)
        return values.reshape(*hidden.shape[:2], self.value_width)


class _HorizonMoE(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        count = config["experts"]
        self.config = config
        self.router = nn.Linear(config["hidden_size"], count, bias=config["moe_gate_bias"])
        expert_config = dict(config, intermediate_size=config["moe_intermediate_size"])
        self.experts = nn.ModuleList(_MLP(expert_config, group) for _ in range(count))
        shared_width = config["moe_intermediate_size"] * config["shared_experts"]
        self.shared_experts = _MLP(dict(config, intermediate_size=shared_width), group) if shared_width else None

    def forward(self, hidden):
        config = self.config
        tokens = hidden.flatten(0, 1)
        weights, selected = _route(tokens, self.router, config, config["experts_per_token"], normalize=config["norm_topk_prob"])
        routed = apply_experts(tokens, self.experts, selected, weights).reshape_as(hidden)
        return routed if self.shared_experts is None else routed + self.shared_experts(hidden)


class _HorizonLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        sparse = config["experts"] and index not in config["mlp_only_layers"] and (index + 1) % config["decoder_sparse_step"] == 0
        attention = _RoutedValueAttention if sparse and config["mova_num_experts"] else _HorizonAttention
        self.norm_class = partial(_GroupedRMSNorm, groups=config["layernorm_num_groups"])
        super().__init__(config, index, heads, kv_heads, head_dim, group,
                         attention_class=attention, mlp_class=_HorizonMoE if sparse else None)


class StandaloneK2Horizon(_StandaloneDecoder):
    family = "k2_horizon"
    layer_class = _HorizonLayer

    def __init__(self, config):
        settings = {
            "head_dim": 128, "attention_gate_func": None, "layernorm_num_groups": 1, "query_key_norm": True,
            "decoder_sparse_step": 1, "moe_gate_bias": False, "moe_intermediate_size": 768, "mova_num_experts": 0,
            "mova_num_experts_per_tok": 0, "experts": 128, "experts_per_token": 8, "shared_experts": 0,
            "router_score_func": "softmax", "router_scaling_factor": 1.0, "norm_topk_prob": False,
            "tie_word_embeddings": False, "use_sliding_window": False, **config,
        }
        layers = _positive_int(settings["layers_hidden"], "layers_hidden")
        width = _positive_int(settings["hidden_size"], "hidden_size")
        norm_groups = _positive_int(settings["layernorm_num_groups"], "layernorm_num_groups")
        head_dim = _positive_int(settings["head_dim"], "head_dim")
        rotation = settings.get("rope_head_dim")
        rotation = head_dim if rotation is None else _positive_int(rotation, "rope_head_dim")
        if rotation > head_dim or rotation % 2 or width % norm_groups:
            raise ValueError("K2-Horizon rotary channels and normalization groups must divide into whole pairs and groups")
        settings["rope_head_dim"] = rotation
        settings["sliding_window"] = settings.get("sliding_window", 4096) if settings["use_sliding_window"] else None
        dense = settings.get("mlp_only_layers")
        if dense is not None and (not isinstance(dense, list) or any(type(i) is not int or not 0 <= i < layers for i in dense)):
            raise ValueError("K2-Horizon dense layers must be layer indices")
        settings["mlp_only_layers"] = dense or []
        _positive_int(settings["decoder_sparse_step"], "decoder_sparse_step")
        for experts, top_k in (("experts", "experts_per_token"), ("mova_num_experts", "mova_num_experts_per_tok")):
            count, top = settings[experts], settings[top_k]
            if type(count) is not int or count < 0 or (count and (type(top) is not int or not 0 < top <= count)):
                raise ValueError(f"K2-Horizon requires a valid {experts} and {top_k}")
        shared = settings["shared_experts"]
        if type(shared) is not int or shared < 0 or settings.get("mlp_bias"):
            raise ValueError("K2-Horizon requires valid shared expert counts and bias-free MLP projections")
        if settings["experts"]:
            _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
        if settings["attention_gate_func"] not in (None, "silu", "softplus") or settings["router_score_func"] not in ("softmax", "sigmoid"):
            raise ValueError("Unsupported K2-Horizon attention gate or routing score")
        for name in ("use_sliding_window", "query_key_norm", "moe_gate_bias", "norm_topk_prob"):
            if type(settings[name]) is not bool:
                raise ValueError(f"K2-Horizon requires a boolean {name}")
        scale = settings["router_scaling_factor"]
        settings["router_scaling_factor"] = 1.0 if scale is None else _positive_float(scale, "router_scaling_factor")
        self.norm_class = partial(_GroupedRMSNorm, groups=norm_groups)
        super().__init__(settings)
        self.register_buffer("frequency_bits", _rotary_inv_freq(rotation, self.rope, "cpu").view(torch.int32), persistent=False)
        self.keep_in_fp32 = {
            f"model.layers.{i}.{path}" for i in range(layers) for path in ("mlp.router.bias", "self_attn.v_router.bias")
        }

    def initialize_runtime_buffers(self, device):
        self.frequency_bits = self.frequency_bits.to(device)

    def rotary_embeddings(self, position_ids, dtype):
        inv_freq = self.frequency_bits.view(torch.float32).to(position_ids.device)
        cos, sin = rotary_cos_sin(position_ids, inv_freq, dtype, self.rope.get("attention_factor", 1.0))
        return cos.unsqueeze(1), sin.unsqueeze(1)

    def project_logits(self, hidden):
        return fixed_row_projection(hidden, self.lm_head, CUDA_PROJECTION_TILE_ROWS)

    def normalize_checkpoint_index(self, index):
        if not self.config["experts"]:
            return index
        return normalize_expert_index(index, self.config["experts"], self.config["hidden_size"],
                                      self.config["moe_intermediate_size"], "K2-Horizon")
