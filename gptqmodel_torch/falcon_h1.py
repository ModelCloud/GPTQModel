# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Falcon-H1 parallel attention and recurrent decoder."""


import torch
from torch import nn
from torch.nn import functional as F

from .hybrid_config import falcon_h1_config
from .hybrid_decoder import HybridDecoder
from .llama import _MLP, _Attention, _RMSNorm
from .mamba2 import _Mixer
from .mamba2_ops import gated_rms_norm


class _FalconAttention(_Attention):
    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k * self.key_multiplier, rotations)


class _FalconMixer(_Mixer):
    def __init__(self, config, index, group):
        super().__init__(config["mamba_settings"], index, group)
        self.factors = config["ssm_multipliers"]
        self.in_multiplier = config["ssm_in_multiplier"]
        self.before = config["mamba_norm_before_gate"]
        if not config["mamba_rms_norm"]:
            self.norm = None

    def project_input(self, hidden):
        packed = self.in_proj(hidden * self.in_multiplier)
        widths = (self.width, self.width, self.state_width, self.state_width, self.heads)
        return torch.cat(
            [part * packed.new_tensor(scale) for part, scale in zip(packed.split(widths, -1), self.factors)], -1
        )

    def gate_output(self, y, gate):
        if self.norm is None:
            return y * F.silu(gate)
        return gated_rms_norm(
            y, gate, self.norm.weight, self.width // self.groups, self.epsilon, norm_before_gate=self.before
        )


class _HybridLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = _FalconAttention(config, index, heads, kv_heads, head_dim, group)
        self.self_attn.key_multiplier = config["key_multiplier"]
        self.mamba = _FalconMixer(config, index, group)
        self.feed_forward = _MLP(config, group)
        self.input_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.pre_ff_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.attn_in = config["attention_in_multiplier"]
        self.attn_out = config["attention_out_multiplier"]
        self.ssm_out = config["ssm_out_multiplier"]
        self.mlp_gate, self.mlp_out = config["mlp_multipliers"]

    def forward(self, x, rotations, mask, recurrent_mask, cache):
        h = self.input_layernorm(x)
        ssm = self.mamba(h, recurrent_mask, cache)
        attn = self.self_attn(h * self.attn_in, rotations, mask, cache)
        x = x + (ssm * self.ssm_out + attn * self.attn_out)
        h = self.pre_ff_layernorm(x)
        mlp = self.feed_forward
        return x + mlp.down_proj(F.silu(mlp.gate_proj(h) * self.mlp_gate) * mlp.up_proj(h)) * self.mlp_out


class StandaloneFalconH1(HybridDecoder):
    family = "falcon_h1"
    layer_class = _HybridLayer

    def __init__(self, config):
        super().__init__(falcon_h1_config(config))

    def prepare_embeddings(self, hidden):
        return hidden * self.config["embedding_multiplier"]

    def project_logits(self, hidden):
        return self.lm_head(hidden) * self.config["lm_head_multiplier"]
