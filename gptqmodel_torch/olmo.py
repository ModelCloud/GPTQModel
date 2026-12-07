# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dense OLMo decoders with parameter-free LayerNorm or per-layer rotary tables."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .llama import _MLP, _Attention, _Layer, _positive_int, _rope_config, _rotary, _StandaloneDecoder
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
        self.kind = config["attention_schedule"][index]

    def forward(self, x, rotations, mask, cache):
        return super().forward(x, rotations[self.kind], mask, cache)


class StandaloneOlmo3(_StandaloneDecoder):
    family = "olmo3"
    layer_class = _Olmo3Layer

    def __init__(self, config):
        if config.get("mlp_bias"):
            raise ValueError("OLMo 3 uses bias-free feedforward projections")
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        kinds = config.get("layer_types")
        if kinds is None:
            kinds = ["full_attention" if (i + 1) % 4 == 0 else "sliding_attention" for i in range(count)]
        if (
            not isinstance(kinds, list)
            or len(kinds) != count
            or any(k not in {"sliding_attention", "full_attention"} for k in kinds)
        ):
            raise ValueError("layer_types must declare full or sliding attention for each OLMo 3 layer")
        window = config.get("sliding_window", 4096)
        if "sliding_attention" in kinds:
            _positive_int(window, "sliding_window")
        params = config.get("rope_parameters") or {}
        if not isinstance(params, dict) or params.keys() - {"full_attention", "sliding_attention"}:
            raise ValueError("OLMo 3 rope_parameters must be keyed by layer type")
        ropes = {}
        for kind in dict.fromkeys(kinds):
            entry = params.get(kind)
            if entry is None and kind == "full_attention":
                entry = config.get("rope_scaling")
            ropes[kind] = _rope_config(
                {
                    **config,
                    "rope_theta": config.get("rope_theta", 500000.0),
                    "rope_parameters": entry or {},
                }
            )
        super().__init__(
            {
                **config,
                "attention_schedule": kinds,
                "layer_types": None,
                "sliding_window": None,
                "rope_parameters": {},
                "rms_norm_eps": config.get("rms_norm_eps", 1e-5),
            }
        )
        self.config = dict(config)
        self.model.norm = _Olmo2Norm(config["hidden_size"], config.get("rms_norm_eps", 1e-5))
        self.ropes = ropes
        self.layer_windows = tuple(window if kind == "sliding_attention" else None for kind in kinds)
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]

    def rotary_embeddings(self, position_ids, dtype):
        return {kind: _rotary(position_ids, self.head_dim, rope, torch.float32) for kind, rope in self.ropes.items()}
