# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Laguna's grouped-query attention, output gates, and layer-specific rotary tables."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import bounded_math_attention
from .decoder_variants import LayerRotaryEmbedding, _PartialRotaryAttention
from .llama import _RMSNorm
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection


_DEFAULT_ROTARY = {
    "full_attention": {"rope_type": "default", "rope_theta": 500000.0, "partial_rotary_factor": 0.5},
    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0},
}


class LagunaLinear(nn.Linear):
    def forward(self, hidden):
        return fixed_row_projection(hidden, super().forward, CUDA_PROJECTION_TILE_ROWS)


class LagunaRotary(LayerRotaryEmbedding):
    def __init__(self, config, head_dim):
        raw = config.get("rope_parameters")
        if raw is None:
            raw = _DEFAULT_ROTARY
        if not isinstance(raw, dict):
            raise ValueError("Laguna rope_parameters must be a dictionary")
        if not raw.keys() & _DEFAULT_ROTARY.keys():
            raw = {"full_attention": raw, "sliding_attention": config.get("swa_rope_parameters") or raw}
        super().__init__(config, dict.fromkeys(config["layer_types"], head_dim), raw)


class LagunaAttention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        schedule = config.get("num_attention_heads_per_layer")
        heads = heads if schedule is None else schedule[index]
        kind = config["layer_types"][index]
        if kind == "sliding_attention" and config.get("swa_attention_sink_enabled", False):
            raise ValueError("Laguna sliding attention sinks are unsupported")
        super().__init__(config, index, heads, kv_heads, head_dim, group)

        self.kind = kind
        self.scale = head_dim**-0.5
        self.per_head_qk_norm = True
        eps = config.get("rms_norm_eps", 1e-6)
        self.q_norm = _RMSNorm(head_dim, eps)
        self.k_norm = _RMSNorm(head_dim, eps)

        gate = config["gating"]
        self.element_gate = gate == "per-element"
        if gate:
            width = heads * head_dim if self.element_gate else heads
            self.g_proj = LagunaLinear(config["hidden_size"], width, bias=False)

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations[self.kind])

    def attend(self, q, k, v, mask):
        if q.dtype in (torch.float16, torch.bfloat16):
            # Attention can round a causal prefix differently when future
            # keys are masked. A Laguna expert cutoff can amplify the drift.
            return bounded_math_attention(q, k, v, mask, self.scale)
        return super().attend(q, k, v, mask)

    def attention_context(self, x, q, k, v, mask):
        context = super().attention_context(x, q, k, v, mask)
        if hasattr(self, "g_proj"):
            gate = F.softplus(self.g_proj(x).float()).to(context.dtype)
            gate = gate.reshape(*x.shape[:2], -1, self.head_dim if self.element_gate else 1)
            context = context * gate.transpose(1, 2)
        return context
