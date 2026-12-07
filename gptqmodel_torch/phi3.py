# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Phi-3 causal decoder with fixed rotary frequencies."""

from torch import nn
from torch.nn import functional as F

from .llama import _Layer, _RMSNorm, _rotate, _StandaloneDecoder, packed_linear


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


class _Phi3MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        self.gate_up_proj = packed_linear(config, width, inner * 2, group, False)
        self.down_proj = packed_linear(config, inner, width, group, False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class _Phi3Layer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _Phi3Attention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _Phi3MLP(config, group)
        width, epsilon = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _RMSNorm(width, epsilon)
        self.post_attention_layernorm = _RMSNorm(width, epsilon)


class StandalonePhi3(_StandaloneDecoder):
    family = "phi3"
    layer_class = _Phi3Layer

    def __init__(self, config):
        rotary = config.get("rope_parameters") or config.get("rope_scaling") or {}
        if not isinstance(rotary, dict) or rotary.get("rope_type", rotary.get("type", "default")) != "default":
            raise ValueError("StandalonePhi3 supports fixed default rotary frequencies")
        if any(config.get(key) for key in ("attention_bias", "mlp_bias", "vision_config", "num_local_experts")):
            raise ValueError("StandalonePhi3 requires bias-free dense text decoder projections")
        config = config.copy()
        config.setdefault("rms_norm_eps", 1e-5)
        super().__init__(config)
