# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Spark decoder with head gates and per-layer rotary widths."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention_keys import FUSED_PROJECTION_ALIASES
from .llama import _MLP, _CanonicalAttention, _Layer, _rotary, _StandaloneDecoder
from .model_config import _partial_rotary_width, _positive_int
from .model_nodes import describe_text_model
from .nn import apply_rotary_prefix


class _SparkAttention(_CanonicalAttention):
    fused_qkv = True
    output_projection_name = "out_proj"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.window = config["sliding_window"] if config["layer_types"][index] == "sliding_attention" else None
        self.g_proj = nn.Linear(config["hidden_size"], heads, bias=config.get("attention_bias", False)) if (
            config["headwise_attn_output_gate"]
        ) else None
        self.activate_gate = torch.sigmoid if config["gate_attn_act_mode"] == "sigmoid" else F.silu

    def position_qk(self, q, k, rotations):
        cos, sin = rotations[self.window]
        return apply_rotary_prefix(q.float(), cos, sin).to(q.dtype), apply_rotary_prefix(k.float(), cos, sin).to(k.dtype)

    def attention_context(self, x, q, k, v, mask):
        context = super().attention_context(x, q, k, v, mask)
        if self.g_proj is None:
            return context
        scores = self.g_proj(x).float().transpose(1, 2).unsqueeze(-1)
        return context * self.activate_gate(scores).to(context.dtype)


class _SparkMLP(_MLP):
    activation = staticmethod(F.gelu)


class _SparkLayer(_Layer):
    attention_class = _SparkAttention
    mlp_class = _SparkMLP

    def forward(self, x, rotations, mask, cache):
        normalized = self.input_layernorm(x).to(self.input_layernorm.weight.dtype)
        x = x + self.self_attn(normalized, rotations, mask, cache)
        normalized = self.post_attention_layernorm(x).to(self.post_attention_layernorm.weight.dtype)
        return x + self.mlp(normalized)


class StandaloneSpark(_StandaloneDecoder):
    family = "spark2_5"
    layer_class = _SparkLayer
    checkpoint_attention_aliases = FUSED_PROJECTION_ALIASES
    token_embedding_name = "embedding"
    tied_embedding_key = "model.embedding.weight"

    def __init__(self, config):
        settings = {"hidden_act": "gelu", "headwise_attn_output_gate": False, "gate_attn_act_mode": "sigmoid", **config}
        if settings["hidden_act"] != "gelu" or type(settings["headwise_attn_output_gate"]) is not bool:
            raise ValueError("Spark requires GELU and a boolean headwise attention gate")
        if settings["gate_attn_act_mode"] not in ("sigmoid", "silu"):
            raise ValueError("Spark attention gates support sigmoid and SiLU")
        layers = _positive_int(settings.get("layers_hidden"), "layers_hidden")
        kinds = settings.get("layer_types")
        if kinds is None:
            kinds = settings["layer_types"] = ["full_attention"] * layers
        if not isinstance(kinds, (list, tuple)) or len(kinds) != layers or any(
            kind not in ("full_attention", "sliding_attention") for kind in kinds
        ):
            raise ValueError("Spark requires one supported attention type per layer")
        rope = settings.get("rope_parameters")
        if rope is None:
            rope = {}
        if not isinstance(rope, dict):
            raise ValueError("Spark requires rotary settings keyed by attention type")
        rope = {kind: rope.get(kind, {}) for kind in set(kinds)}
        if any(not isinstance(item, dict) or item.get("rope_type", "default") != "default" or
               item.keys() - {"rope_type", "rope_theta", "partial_rotary_factor"} for item in rope.values()):
            raise ValueError("Spark requires unscaled per-layer rotary settings")
        settings["rope_parameters"] = rope
        super().__init__(settings)
        describe_text_model(self)
        self.rotary_widths = {
            window: _partial_rotary_width({"rope_parameters": settings["rope_parameters"][kind]}, self.head_dim, 1.0)
            for window, kind in zip(self.layer_windows, settings["layer_types"], strict=True)
        }

    def prepare_embeddings(self, hidden):
        return hidden.float()

    def project_logits(self, hidden):
        return super().project_logits(hidden.to(self.dtype))

    def rotary_embeddings(self, position_ids, dtype):
        return {
            window: _rotary(position_ids, self.rotary_widths[window], rope, torch.float32)
            for window, rope in self.rope.items()
        }

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        # Spark rotates at physical cache slots even when the caller supplies logical token positions.
        offsets = torch.tensor([request.position for request in cache.requests], device=position_ids.device) if (
            getattr(cache, "is_paged_dispatch_cache", False)
        ) else (cache.get_seq_length() if cache is not None else 0)
        positions = torch.arange(position_ids.size(1), device=position_ids.device) + torch.as_tensor(
            offsets, device=position_ids.device,
        ).reshape(-1, 1)
        return self.rotary_embeddings(positions, dtype)
