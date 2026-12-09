# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Beam causal decoding with mixed attention and grouped routed experts."""

import math

import torch
from torch import nn

from .attention import eager_gqa
from .deepseek import _fp32_router_keys, _GroupedExpertDecoder, _RoutedMLP, _validate_groups
from .llama import _MLP, _Attention, _positive_float, _positive_int, _rotary, packed_linear
from .llama_layers import gate_up_product
from .mla import grouped_expert_indices
from .nn import rms_norm, softcap_logits


class BeamRMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return (rms_norm(x.float(), self.eps) * self.weight.float()).to(x.dtype)


def beam_gated_product(gate, up, activation, *, post_activation_limit=None):
    hidden = gate_up_product(activation(gate.float()), up.float(), post_activation_limit=post_activation_limit)
    return hidden.to(gate.dtype)


def beam_route(logits, correction, groups, keep, top_k, normalize, *, stable=False):
    scores = logits.sigmoid()
    selected = grouped_expert_indices(scores + correction, groups, keep, top_k, stable=stable, inactive_score=-torch.inf)
    weights = scores.gather(1, selected)
    if normalize:
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
    return weights, selected


def beam_residual(stream, update, count):
    return stream * math.sqrt((count - 1) / count) + update * (1 / math.sqrt(count))


def beam_query_scale(position_ids):
    return (1 + (position_ids[:, None, :, None].float() + 1) / 2048) ** 0.1


def beam_attention_gate(attended, gate, bias):
    return attended * (gate.reshape_as(attended) + bias[:, None]).sigmoid()


class _BeamAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.scale = head_dim ** -0.5
        self.per_head_qk_norm = True
        eps = config["rms_norm_eps"]
        self.q_norm = BeamRMSNorm(head_dim, eps)
        self.k_norm = BeamRMSNorm(head_dim, eps)
        self.gate_proj = packed_linear(config, config["hidden_size"], heads * head_dim, group, False)
        self.gate_bias = nn.Parameter(torch.zeros(heads))

    def position_qk(self, q, k, positions):
        if isinstance(positions, tuple):
            q_rot, k_rot = super().position_qk(q.float(), k.float(), positions)
            return q_rot.to(q.dtype), k_rot.to(k.dtype)
        return (q.float() * positions).to(q.dtype), k

    def attention_context(self, x, q, k, v, mask):
        attended, _ = eager_gqa(q, k, v, mask, self.scale, self.repeats, 0.0, False, causal=mask is None)
        return beam_attention_gate(attended, self.gate_proj(x), self.gate_bias).transpose(1, 2)


class _BeamMLP(_MLP):
    def _gate_up_product(self, x, activation, *, post_activation_limit=None):
        gate = getattr(self, self.gate_name)(x)
        up = getattr(self, self.up_name)(x)
        return beam_gated_product(gate, up, activation, post_activation_limit=post_activation_limit)


class _BeamSparseMLP(_RoutedMLP):
    expert_class = _BeamMLP
    wide_expert_sum = True

    def route(self, logits):
        config = self.config
        return beam_route(
            logits, self.gate.e_score_correction_bias, config["n_group"], config["topk_group"],
            config["num_experts_per_tok"], config["norm_topk_prob"], stable=True,
        )

    def forward(self, hidden):
        return super().forward(hidden) * self.config["routed_scaling_factor"]


class _BeamLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.count = 2 + 2 * index
        self.self_attn = _BeamAttention(config, index, heads, kv_heads, head_dim, group)
        mlp = _BeamMLP if config["mlp_layer_types"][index] == "dense" else _BeamSparseMLP
        self.mlp = mlp(config, group)
        width = config["hidden_size"]
        eps = config["rms_norm_eps"]
        self.input_layernorm = BeamRMSNorm(width, eps)
        self.post_attention_layernorm = BeamRMSNorm(width, eps)
        self.pre_feedforward_layernorm = BeamRMSNorm(width, eps)
        self.post_feedforward_layernorm = BeamRMSNorm(width, eps)

    def forward(self, x, positions, mask, cache):
        attn = self.self_attn(self.input_layernorm(x), positions, mask, cache)
        x = beam_residual(x, self.post_attention_layernorm(attn), self.count)
        mlp = self.mlp(self.pre_feedforward_layernorm(x))
        return beam_residual(x, self.post_feedforward_layernorm(mlp), self.count + 1)


class StandaloneBeam(_GroupedExpertDecoder):
    family = "beam"
    layer_class = _BeamLayer
    norm_class = BeamRMSNorm

    def __init__(self, config):
        # Defaults match the native configuration. The two layer schedules may
        # independently select global attention and routed feed-forward blocks.
        settings = {
            "vocab_size": 151936,
            "hidden_size": 5120,
            "intermediate_size": 20480,
            "num_hidden_layers": 52,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "sliding_window": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 2560,
            "n_group": 8,
            "topk_group": 4,
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.5,
            "final_logit_softcapping": 30.0,
            **config,
        }
        count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        types = settings.get("layer_types")
        if types is None:
            types = ["full_attention" if (i + 1) % 6 == 0 or i == count - 1 else "sliding_attention" for i in range(count)]
        settings["layer_types"] = types
        mlps = settings.get("mlp_layer_types")
        if mlps is None:
            mlps = ["dense" if i < 3 else "sparse" for i in range(count)]
        if not isinstance(mlps, list) or len(mlps) != count or any(kind not in ("dense", "sparse") for kind in mlps):
            raise ValueError("Beam mlp_layer_types must specify dense or sparse for each layer")
        settings["mlp_layer_types"] = mlps
        settings["n_routed_experts"] = _positive_int(settings["num_experts"], "num_experts")
        settings["n_shared_experts"] = 0
        _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
        _positive_float(settings["routed_scaling_factor"], "routed_scaling_factor")
        _validate_groups(settings)
        if settings.get("mlp_bias") or settings.get("num_nextn_predict_layers"):
            raise ValueError("Standalone Beam requires the causal checkpoint with bias-free feed-forward projections")
        cap = settings["final_logit_softcapping"]
        self.logit_cap = cap if cap in (0, None) else _positive_float(cap, "final_logit_softcapping")
        parameters = settings.get("rope_parameters")
        if parameters is None:
            parameters = {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}, "full_attention": None}
        if not isinstance(parameters, dict) or any(
            key not in ("full_attention", "sliding_attention") or (value is not None and not isinstance(value, dict))
            for key, value in parameters.items()
        ):
            raise ValueError("Beam rope_parameters must be keyed by attention type")
        settings["rope_parameters"] = parameters
        super().__init__(settings)
        self.keep_in_fp32 = _fp32_router_keys(self)

    def rotary_embeddings(self, position_ids, dtype):
        return {
            window: beam_query_scale(position_ids) if rope is None else _rotary(position_ids, self.head_dim, rope, torch.float32)
            for window, rope in self.rope.items()
        }

    def run_layers(self, x, input_ids, rotations, masks, cache, *, logits_to_keep=0):
        for layer, window in zip(self.model.layers, self.layer_windows, strict=True):
            x = layer(x, rotations[window], masks[window], cache)
        rows = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        return x[:, rows]

    def project_logits(self, hidden):
        logits = super().project_logits(hidden).float()
        return softcap_logits(logits, self.logit_cap or None)
