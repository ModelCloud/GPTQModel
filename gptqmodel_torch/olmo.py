# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dense OLMo decoders with parameter-free LayerNorm or per-layer rotary tables."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .dense_decoder_config import olmo3_config
from .llama import _MLP, _Attention, _Layer, _rotary, _StandaloneDecoder
from .olmo2 import _Layer as _Olmo2Layer
from .olmo2 import _Olmo2Attention, _Olmo2Norm


class _LayerNorm(nn.LayerNorm):
    def __init__(self, width):
        super().__init__(width, elementwise_affine=False)

    def forward(self, x):
        return F.layer_norm(x.float(), self.normalized_shape, eps=self.eps).to(x.dtype)


class _OlmoAttention(_Attention):
    def __init__(self, config, *args):
        super().__init__(config, *args)
        self.clip_qkv = config.get("clip_qkv")

    def project_qkv(self, x):
        projections = super().project_qkv(x)
        if self.clip_qkv is not None:
            return tuple(value.clamp(-self.clip_qkv, self.clip_qkv) for value in projections)
        return projections


class _OlmoLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _OlmoAttention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _MLP(config, group)
        self.input_layernorm = _LayerNorm(config["hidden_size"])
        self.post_attention_layernorm = _LayerNorm(config["hidden_size"])


class StandaloneOlmo(_StandaloneDecoder):
    family = "olmo"
    layer_class = _OlmoLayer

    def __init__(self, config):
        clip = config.get("clip_qkv")
        if clip is not None and (type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0):
            raise ValueError("clip_qkv must be a finite nonnegative number")
        if config.get("sliding_window") is not None or config.get("mlp_bias"):
            raise ValueError("OLMo requires full attention and bias-free feedforward projections")
        super().__init__(config)
        self.model.norm = _LayerNorm(config["hidden_size"])


class _Olmo3Attention(_Olmo2Attention):
    def position_qk(self, q, k, rotations):
        # OLMo 3 applies FP32 rotary tables before rounding each projection.
        q_rot, k_rot = super().position_qk(q, k, rotations)
        return q_rot.to(q.dtype), k_rot.to(k.dtype)


class _Olmo3Layer(_Olmo2Layer):
    attention_class = _Olmo3Attention

    def __init__(self, config, index, *args):
        super().__init__(config, index, *args)
        self.kind = config["layer_types"][index]

    def forward(self, x, rotations, mask, cache):
        return super().forward(x, rotations[self.kind], mask, cache)


class StandaloneOlmo3(_StandaloneDecoder):
    norm_class = _Olmo2Norm
    family = "olmo3"
    layer_class = _Olmo3Layer

    def __init__(self, config):
        settings = olmo3_config(config)
        super().__init__(settings)
        self.ropes = {kind: self.rope[window] for kind, window in zip(settings["layer_types"], self.layer_windows)}

    def rotary_embeddings(self, position_ids, dtype):
        return {kind: _rotary(position_ids, self.head_dim, rope, torch.float32) for kind, rope in self.ropes.items()}
