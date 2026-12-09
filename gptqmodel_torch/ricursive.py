# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ripple causal decoding with gated attention and the original embedding stream."""

import torch
from torch import nn

from .llama import _MLP, _Attention, _Layer, _positive_float, _positive_int, _StandaloneDecoder, packed_linear
from .llama_layers import clamped_glu
from .nn import apply_rotary


def ripple_value_input(hidden, seed, blend_logit):
    blend = blend_logit[0].sigmoid().to(hidden.dtype)
    return torch.lerp(seed.to(hidden.dtype), hidden, blend)


def ripple_attention_gate(context, gate, full_precision):
    gate = gate.float() if full_precision else gate
    return context * gate.sigmoid().to(context.dtype)


def ripple_rotary(x, cos, sin):
    return apply_rotary(x.float(), cos.float(), sin.float()).to(x.dtype)


class _RippleAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.per_head_qk_norm = True
        self._init_qk_norms(head_dim, config.get("rms_norm_eps", 1e-6))
        self.rotates = config["layer_types"][index] == "sliding_attention"
        self.gate_full_precision = config["gate_full_precision"]
        if config["use_gated_attention"]:
            self.g_proj = packed_linear(config, config["hidden_size"], heads * head_dim, group, False)
        if config["use_valres"]:
            self.value_res_lambda = nn.Parameter(torch.zeros(1))

    def forward(self, x, rotations, mask, cache, *, value_residual=None):
        rotations = rotations if self.rotates else None
        if value_residual is None:
            return super().forward(x, rotations, mask, cache)
        mixed_values = ripple_value_input(x, value_residual, self.value_res_lambda)
        heads = self.reshape_qkv_heads(self.q_proj(x), self.k_proj(x), self.v_proj(mixed_values))
        return self.forward_projected(x, heads, rotations, mask, cache)

    def position_qk(self, q, k, rotations):
        if rotations is None:
            return q, k
        return ripple_rotary(q, *rotations), ripple_rotary(k, *rotations)

    def attention_context(self, x, q, k, v, mask):
        result = super().attention_context(x, q, k, v, mask)
        if hasattr(self, "g_proj"):
            gate = self.g_proj(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
            result = ripple_attention_gate(result, gate, self.gate_full_precision)
        return result


class _RippleMLP(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.limit = config.get("ffn_clamp_threshold")

    def _gate_up_product(self, x, activation, *, post_activation_limit=None):
        if not self.limit:
            return super()._gate_up_product(x, activation, post_activation_limit=post_activation_limit)
        return clamped_glu(self.gate_proj(x), self.up_proj(x), activation, self.limit)


class _RippleLayer(_Layer):
    attention_class = _RippleAttention
    mlp_class = _RippleMLP

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.mlp_chunk_size = config["mlp_chunk_size"]
        width, eps = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        self.pre_feedforward_layernorm = self.norm_class(width, eps)
        self.post_feedforward_layernorm = self.norm_class(width, eps)

    def forward(self, x, rotations, mask, cache, *, value_residual=None):
        attended = self.self_attn(self.input_layernorm(x), rotations, mask, cache, value_residual=value_residual)
        x = x + self.post_attention_layernorm(attended)
        return x + self.post_feedforward_layernorm(self.feedforward(self.pre_feedforward_layernorm(x)))

    def feedforward(self, x):
        chunk_size = self.mlp_chunk_size
        if not chunk_size or x.numel() // x.size(-1) <= chunk_size:
            return self.mlp(x)
        rows = x.reshape(-1, x.size(-1))
        return torch.cat([self.mlp(part) for part in rows.split(chunk_size)]).reshape_as(x)


class StandaloneRicursive(_StandaloneDecoder):
    family = "ricursive"
    layer_class = _RippleLayer

    def __init__(self, config):
        config = {
            "sliding_window": 1024, "use_gated_attention": True, "gate_full_precision": True,
            "use_valres": False, "mlp_chunk_size": 2048, **config,
        }
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        if config.get("layer_types") is None:
            config["layer_types"] = ["full_attention" if i % 5 == 4 else "sliding_attention" for i in range(count)]
        for name in ("use_gated_attention", "gate_full_precision", "use_valres"):
            if type(config[name]) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if type(config["mlp_chunk_size"]) is not int or config["mlp_chunk_size"] < 0:
            raise ValueError("mlp_chunk_size must be a nonnegative integer")
        if config.get("embed_scale") is not None:
            _positive_float(config["embed_scale"], "embed_scale")
        if config.get("ffn_clamp_threshold"):
            _positive_float(config["ffn_clamp_threshold"], "ffn_clamp_threshold")
        if any(config.get(name) for name in ("attention_bias", "mlp_bias", "vision_config")):
            raise ValueError("Ripple requires a bias-free text decoder")
        super().__init__(config)
        if self.rope["type"] != "default":
            raise ValueError("Ripple requires unscaled rotary frequencies")

    def prepare_embeddings(self, hidden):
        scale = self.config.get("embed_scale")
        return hidden if scale is None else hidden * scale

    def run_layers(self, x, input_ids, rotations, masks, cache):
        residual = x if self.config["use_valres"] else None
        for layer, window in zip(self.model.layers, self.layer_windows, strict=True):
            x = layer(x, rotations, masks[window], cache, value_residual=residual)
        return x
