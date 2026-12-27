# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone MiniMax-Text-01 with Lightning and full attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .decoder_variants import _PartialRotaryAttention
from .hybrid_decoder import HybridDecoder
from .lightning import lightning_blocks, lightning_head_rates
from .llama import _MLP, _Attention, _Layer, _RMSNorm, _rotary, packed_linear
from .mixtral import SparseExpertMLP, StandaloneMixtral
from .model_config import _partial_rotary_width, _positive_int, attention_head_dim


class _MiniMaxFullAttention(_PartialRotaryAttention):
    def position_qk(self, q, k, rotations):
        q_rotated, k_rotated = super().position_qk(q, k, rotations)
        return q_rotated.to(q.dtype), k_rotated.to(k.dtype)


class _MiniMaxLightningAttention(_Attention):
    is_fused_qkv = True
    output_projection_name = "out"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, heads, head_dim, group)
        width = heads * head_dim
        self.norm = _RMSNorm(width, 1e-6)
        self.output_gate = packed_linear(config, config["hidden_size"], width, group, False)
        self.heads = heads
        self.block_size = config["block_size"]
        layers = config["layers_hidden"]
        multiplier = 1 - index / (layers - 1 + 1e-5) + 1e-5
        slope = lightning_head_rates(heads) * multiplier
        self.register_buffer("slope_bits", slope.view(torch.int32), persistent=False)

    def project_heads(self, x):
        # The published rows interleave the three projections within each head.
        fused = F.silu(self.fused_qkv(x)).unflatten(-1, (self.heads, 3 * self.head_dim))
        return fused.transpose(1, 2).float().chunk(3, dim=-1)

    def forward(self, x, rotations, mask, cache, *, cache_slot=None, recurrent_mask=None):
        q, k, v = self.project_heads(x)
        if recurrent_mask is not None:
            q = q * recurrent_mask[:, None]
            v = v * recurrent_mask[:, None]
        slot = self.index if cache_slot is None else cache_slot
        state = None if cache is None else cache.get_recurrent_state(slot)
        slope = self.slope_bits.to(x.device).view(torch.float32)[:, None, None]
        result, state = lightning_blocks(q, k, v, state, slope, self.block_size)
        if cache is not None:
            cache.update_recurrent_state(state, slot)
        context = result.transpose(1, 2).flatten(-2).to(x.dtype)
        return self.project_output(self.norm(context) * self.output_gate(x).sigmoid())


class _MiniMax01Layer(_Layer):
    mlp_class = SparseExpertMLP

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        self.lightning = config["layer_types"][index] == "linear_attention"
        attention = _MiniMaxLightningAttention if self.lightning else _MiniMaxFullAttention
        super().__init__(config, index, heads, kv_heads, head_dim, group, attention_class=attention)
        self.postnorm = config["postnorm"]
        prefix = "linear_attn" if self.lightning else "full_attn"
        self.attn_alpha = config.get(f"{prefix}_alpha_factor", 1.0)
        self.attn_beta = config.get(f"{prefix}_beta_factor", 1.0)
        self.mlp_alpha = config.get("mlp_alpha_factor", 1.0)
        self.mlp_beta = config.get("mlp_beta_factor", 1.0)
        if config["shared_intermediate_size"]:
            self.shared_experts = _MLP(config, group)
            self.coefficient = nn.Linear(config["hidden_size"], 1, bias=False)
        else:
            self.shared_experts = None

    def forward(self, x, rotations, mask, recurrent_mask, cache):
        h = self.input_layernorm(x)
        attention = self.self_attn
        update = (
            attention(h, rotations, mask, cache, recurrent_mask=recurrent_mask)
            if self.lightning else attention(h, rotations, mask, cache)
        )
        x = (h if self.postnorm else x) * self.attn_alpha + update * self.attn_beta
        h = self.post_attention_layernorm(x)
        update = self.mlp(h)
        if self.shared_experts is not None:
            coefficient = F.linear(h.float(), self.coefficient.weight.float()).sigmoid().to(h.dtype)
            update = update * (1 - coefficient) + self.shared_experts(h) * coefficient
        return (h if self.postnorm else x) * self.mlp_alpha + update * self.mlp_beta


class StandaloneMiniMax01(HybridDecoder, StandaloneMixtral):
    family = "minimax"
    layer_class = _MiniMax01Layer
    expert_checkpoint_family = "MiniMax-Text-01"
    final_norm_name = "norm"
    mask_single_recurrent_token = True

    @staticmethod
    def checkpoint_export_key(name):
        return name.replace(".shared_experts.", ".shared_mlp.")

    def __init__(self, config):
        settings = {"block_size": 256, "postnorm": True, "shared_intermediate_size": 0, **config}
        layers = _positive_int(settings.get("layers_hidden"), "layers_hidden")
        heads = _positive_int(settings.get("attention_heads"), "attention_heads")
        width = _positive_int(settings.get("hidden_size"), "hidden_size")
        head_dim = attention_head_dim(settings.get("head_dim"), width, heads)
        _positive_int(settings["block_size"], "block_size")
        if settings.get("layer_types") is None:
            settings["layer_types"] = ["linear_attention" if i % 2 else "full_attention" for i in range(layers)]
        layout = settings["layer_types"]
        if not isinstance(layout, list) or len(layout) != layers or any(
            kind not in ("linear_attention", "full_attention") for kind in layout
        ):
            raise ValueError("MiniMax-Text-01 requires a full or Lightning attention type for each layer")
        shared = settings["shared_intermediate_size"]
        if type(shared) is not int or shared < 0 or type(settings["postnorm"]) is not bool:
            raise ValueError("Invalid MiniMax shared expert width or postnorm setting")
        if shared and settings.get("shared_moe_mode", "sigmoid") != "sigmoid":
            raise ValueError("MiniMax-Text-01 requires sigmoid shared-expert mixing")
        for kind in ("linear_attn", "full_attn", "mlp"):
            for coefficient in ("alpha", "beta"):
                key = f"{kind}_{coefficient}_factor"
                factor = settings.get(key, 1.0)
                if type(factor) not in (float, int) or not math.isfinite(factor):
                    raise ValueError(f"{key} must be finite")
        rotary = settings.get("rotary_dim")
        if rotary is None:
            rotary = _partial_rotary_width(settings, head_dim, 1.0)
        if type(rotary) is not int or not 2 <= rotary <= head_dim or rotary % 2:
            raise ValueError("MiniMax-Text-01 rotary_dim must be even and between two and head_dim")
        self.rotary_width = rotary
        super().__init__(settings)

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, torch.float32)

    def initialize_runtime_buffers(self, device):
        for layer in self.model.layers:
            if layer.lightning:
                layer.self_attn.slope_bits = layer.self_attn.slope_bits.to(device)
