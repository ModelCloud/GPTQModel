# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Phi-3 causal decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import split_gate_up_index
from .llama import _MLP, _Layer, _positive_float, _positive_int, _RMSNorm, _rotate, _StandaloneDecoder, packed_linear
from .nn import rotary_cos_sin


class _Phi3Attention(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        width = config["hidden_size"]
        self.index = index
        self.head_dim = head_dim
        self.head_counts = (heads, kv_heads, kv_heads)
        self.repeats = heads // kv_heads
        self.qkv_proj = packed_linear(config, width, sum(self.head_counts) * head_dim, group, False)
        self.o_proj = packed_linear(config, heads * head_dim, width, group, False)

    def forward(self, x, rotations, mask, cache):
        fused = self.qkv_proj(x).reshape(*x.shape[:2], -1, self.head_dim).transpose(1, 2)
        q, k, v = fused.split(self.head_counts, dim=1)
        q, k = _rotate(q, *rotations), _rotate(k, *rotations)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        if self.repeats != 1:
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and x.size(1) > 1)
        return self.o_proj(output.transpose(1, 2).reshape(*x.shape[:2], -1))


class _FusedPhi3MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        self.gate_up_proj = packed_linear(config, width, inner * 2, group, False)
        self.down_proj = packed_linear(config, inner, width, group, False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class _Phi3Layer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group, fused):
        nn.Module.__init__(self)
        self.self_attn = _Phi3Attention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _FusedPhi3MLP(config, group) if fused else _MLP(config, group)
        width, epsilon = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _RMSNorm(width, epsilon)
        self.post_attention_layernorm = _RMSNorm(width, epsilon)


class StandalonePhi3(_StandaloneDecoder):
    family = "phi3"

    def layer_class(self, config, index, heads, kv_heads, head_dim, group):
        return _Phi3Layer(config, index, heads, kv_heads, head_dim, group, index in self._fused_layers)

    def __init__(self, config, *, fused_layers=()):
        rotary = config.get("rope_parameters") or config.get("rope_scaling") or {}
        if not isinstance(rotary, dict):
            raise ValueError("Expected a Phi-3 rotary configuration")
        kind = rotary.get("rope_type", rotary.get("type", "default"))
        if kind not in ("default", "longrope", "su") or rotary.get("type", kind) != kind:
            raise ValueError(f"Unsupported Phi-3 rotary type {kind!r}")
        if any(config.get(key) for key in ("attention_bias", "mlp_bias", "vision_config", "num_local_experts")):
            raise ValueError("StandalonePhi3 requires bias-free dense text decoder projections")
        config = config.copy()
        config.setdefault("rms_norm_eps", 1e-5)
        self._fused_layers = frozenset(fused_layers)
        self.dispatch_full_prefill = kind != "default"
        if not self.dispatch_full_prefill:
            super().__init__(config)
            return
        if rotary.keys() - {
            "rope_type", "type", "rope_theta", "partial_rotary_factor", "original_max_position_embeddings",
            "factor", "attention_factor", "short_factor", "long_factor",
        } or rotary.get("partial_rotary_factor", config.get("partial_rotary_factor", 1)) != 1:
            raise ValueError("Unexpected Phi-3 LongRoPE parameters")
        self.original_length = _positive_int(
            rotary.get("original_max_position_embeddings", config.get("original_max_position_embeddings")),
            "original_max_position_embeddings",
        )
        maximum = _positive_int(config.get("max_position_embeddings"), "max_position_embeddings")
        if not 1 < self.original_length < maximum:
            raise ValueError("Phi-3 LongRoPE requires an original context between one and max_position_embeddings")
        factor = rotary.get("factor")
        factor = maximum / self.original_length if factor is None else _positive_float(factor, "factor")
        scale = rotary.get("attention_factor")
        if scale is None:
            scale = math.sqrt(1 + math.log(max(1, factor)) / math.log(self.original_length))
        self.rotary_scale = _positive_float(scale, "attention_factor")
        fixed = {"rope_theta": rotary.get("rope_theta", config.get("rope_theta", 10000.0))}
        super().__init__(dict(config, rope_parameters=fixed))
        self.config = config
        self.longrope_factors = tuple(self._frequency_factors(rotary, name) for name in ("short_factor", "long_factor"))

    def _frequency_factors(self, config, name):
        factors = config.get(name)
        if not isinstance(factors, (tuple, list)) or len(factors) != self.head_dim // 2:
            raise ValueError(f"{name} requires one value per rotary frequency")
        return tuple(_positive_float(value, name) for value in factors)

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_embeddings_for_step(position_ids, dtype, None)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        if not self.dispatch_full_prefill:
            return super().rotary_embeddings(position_ids, dtype)
        device = position_ids.device
        short, long = torch.tensor(self.longrope_factors, device=device, dtype=torch.float32)
        last = position_ids.amax(dim=-1, keepdim=True) if getattr(cache, "is_paged_dispatch_cache", False) else position_ids.max()
        factors = torch.where(last >= self.original_length, long, short).unsqueeze(-2)
        powers = torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim
        inverse = (factors * self.rope["theta"] ** powers).reciprocal()
        cos, sin = rotary_cos_sin(position_ids, inverse, dtype, self.rotary_scale)
        return cos.unsqueeze(1), sin.unsqueeze(1)

    @classmethod
    def from_packed_index(cls, config, index):
        return cls(config, fused_layers=fused_gate_up_layers(config, index))

    def normalize_checkpoint_index(self, index):
        return split_gate_up_index(index, self.config, fused_layers=self._fused_layers)


def fused_gate_up_layers(config, index, prefix="model.layers"):
    # A packed gate/up operand may share AWQ words or a GPTQ group map.
    return [
        i for i in range(config["num_hidden_layers"])
        if f"{prefix}.{i}.mlp.gate_up_proj.qweight" in index.refs
    ]
