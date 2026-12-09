# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Laguna's grouped-query attention, output gates, and layer-specific rotary tables."""

import torch
from torch import nn
from torch.nn import functional as F

from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .llama import _RMSNorm, _rope_config, _rotary_inv_freq
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection, rotary_cos_sin


_DEFAULT_ROTARY = {
    "full_attention": {"rope_type": "default", "rope_theta": 500000.0, "partial_rotary_factor": 0.5},
    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0},
}
_ATTENTION_SCORE_ELEMENTS = 4 * 1024**2


def _math_attention(q, k, v, mask, scale):
    batch, heads, queries, _ = q.shape
    kv_heads, keys = k.shape[1:3]
    repeats = heads // kv_heads
    # FP32 contractions can also change rounded results across CUDA prefill
    # and append shapes. Use FP64 there and keep the score budget in bytes.
    wide_dtype = torch.float64 if q.device.type == "cuda" else torch.float32
    score_elements = _ATTENTION_SCORE_ELEMENTS // (2 if wide_dtype == torch.float64 else 1)
    group_stride = max(1, min(kv_heads, score_elements // (batch * repeats * keys)))
    query_stride = max(1, score_elements // (batch * group_stride * repeats * keys))
    result = torch.empty_like(q)
    key_positions = torch.arange(keys, device=q.device) if mask is None and queries > 1 else None
    # Bound the math operator's scores by tiling queries and KV-head groups,
    # with a one-query/group minimum. This leaves SDPA backend flags alone.
    for group_start in range(0, kv_heads, group_stride):
        group_stop = min(group_start + group_stride, kv_heads)
        groups = slice(group_start, group_stop)
        head_slice = slice(group_start * repeats, group_stop * repeats)
        key, value = k[:, groups].to(wide_dtype), v[:, groups].to(wide_dtype)
        head_mask = mask[..., head_slice, :, :] if mask is not None and mask.ndim >= 3 and mask.size(-3) > 1 else mask
        for start in range(0, queries, query_stride):
            stop = min(start + query_stride, queries)
            query_mask = head_mask
            if key_positions is not None:
                query_positions = torch.arange(start + keys - queries, stop + keys - queries, device=q.device)
                query_mask = key_positions <= query_positions[:, None]
            elif query_mask is not None and query_mask.size(-2) != 1:
                query_mask = query_mask[..., start:stop, :]
            if query_mask is not None:
                if query_mask.dtype == torch.bool:
                    query_mask = torch.zeros_like(query_mask, dtype=wide_dtype).masked_fill_(~query_mask, float("-inf"))
                else:
                    query_mask = query_mask.to(wide_dtype)
            result[:, head_slice, start:stop] = torch._scaled_dot_product_attention_math(
                q[:, head_slice, start:stop].to(wide_dtype), key, value, query_mask, scale=scale, enable_gqa=repeats != 1,
            )[0]
    return result


class LagunaLinear(nn.Linear):
    def forward(self, hidden):
        return fixed_row_projection(hidden, super().forward, CUDA_PROJECTION_TILE_ROWS)


class LagunaRotary(nn.Module):
    def __init__(self, config, head_dim):
        super().__init__()
        raw = config.get("rope_parameters")
        if raw is None:
            raw = _DEFAULT_ROTARY
        if not isinstance(raw, dict):
            raise ValueError("Laguna rope_parameters must be a dictionary")
        if not raw.keys() & _DEFAULT_ROTARY.keys():
            raw = {"full_attention": raw, "sliding_attention": config.get("swa_rope_parameters") or raw}
        self.scales = {}
        for kind in dict.fromkeys(config["layer_types"]):
            settings = raw.get(kind)
            if not isinstance(settings, dict):
                raise ValueError(f"Laguna requires rotary parameters for {kind}")
            layer_config = {**config, "rope_parameters": settings}
            width = _partial_rotary_width(layer_config, head_dim, 1.0)
            rope = _rope_config(layer_config)
            frequencies = _rotary_inv_freq(width, rope, "cpu")
            # Preserve the CPU-built float32 frequencies through module dtype casts.
            self.register_buffer(f"{kind}_frequency_bits", frequencies.view(torch.int32), persistent=False)
            self.scales[kind] = rope.get("attention_factor", 1.0)

    def initialize_runtime_buffers(self, device):
        self.to(device=device)

    def forward(self, position_ids, dtype):
        rotations = {}
        for kind, scale in self.scales.items():
            frequencies = getattr(self, f"{kind}_frequency_bits").to(position_ids.device).view(torch.float32)
            cos, sin = rotary_cos_sin(position_ids, frequencies, dtype, scale)
            rotations[kind] = (cos.unsqueeze(1), sin.unsqueeze(1))
        return rotations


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
            return _math_attention(q, k, v, mask, self.scale)
        return super().attend(q, k, v, mask)

    def attention_context(self, x, q, k, v, mask):
        context = super().attention_context(x, q, k, v, mask)
        if hasattr(self, "g_proj"):
            gate = F.softplus(self.g_proj(x).float()).to(context.dtype)
            gate = gate.reshape(*x.shape[:2], -1, self.head_dim if self.element_gate else 1)
            context = context * gate.transpose(1, 2)
        return context
