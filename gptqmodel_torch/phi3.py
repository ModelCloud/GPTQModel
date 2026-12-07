# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Phi-3 causal decoder with fixed rotary frequencies."""

from dataclasses import replace

from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .llama import _MLP, _Layer, _RMSNorm, _rotate, _StandaloneDecoder, packed_linear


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
        if not isinstance(rotary, dict) or rotary.get("rope_type", rotary.get("type", "default")) != "default":
            raise ValueError("StandalonePhi3 supports fixed default rotary frequencies")
        if any(config.get(key) for key in ("attention_bias", "mlp_bias", "vision_config", "num_local_experts")):
            raise ValueError("StandalonePhi3 requires bias-free dense text decoder projections")
        config = config.copy()
        config.setdefault("rms_norm_eps", 1e-5)
        self._fused_layers = frozenset(fused_layers)
        super().__init__(config)

    @classmethod
    def from_packed_index(cls, config, index):
        # Early standalone exports kept one packed gate/up operand. Its AWQ
        # words can straddle the gate/up boundary, and GPTQ owns one group map.
        fused = [
            i for i in range(config["num_hidden_layers"]) if f"model.layers.{i}.mlp.gate_up_proj.qweight" in index.refs
        ]
        return cls(config, fused_layers=fused)

    def normalize_checkpoint_index(self, index):
        refs = dict(index.refs)
        inner, width = self.config["intermediate_size"], self.config["hidden_size"]
        for i in range(self.config["num_hidden_layers"]):
            prefix = f"model.layers.{i}.mlp."
            ref = refs.pop(prefix + "gate_up_proj.weight", None)
            if ref is None:
                continue
            if ref.shape != (2 * inner, width):
                raise ValueError(f"Invalid Phi-3 fused gate/up shape {ref.shape}")
            half = ref.wire.nbytes // 2
            for part, projection in enumerate(("gate_proj", "up_proj")):
                name = prefix + projection + ".weight"
                if name in refs or i in self._fused_layers:
                    raise ValueError(f"Conflicting Phi-3 projection layout for {prefix}gate_up_proj")
                begin = ref.wire.begin + part * half
                wire = ref.wire._replace(shape=(inner, width), begin=begin, end=begin + half)
                refs[name] = replace(ref, wire=wire)
        return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
