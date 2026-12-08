# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 text decoding with position-dependent query scaling."""

import math

from torch.nn import functional as F

from .llama import _Attention, _Layer, _positive_int, _StandaloneDecoder


class _MinistralAttention(_Attention):
    def position_qk(self, q, k, rotations):
        cos, sin, gain = rotations
        q, k = super().position_qk(q, k, (cos, sin))
        if gain is not None:
            q = q * gain
        return q, k


class _MinistralLayer(_Layer):
    attention_class = _MinistralAttention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        activation = config.get("hidden_act", "silu")
        if activation == "gelu":
            self.mlp.activation = F.gelu


class StandaloneMinistral3(_StandaloneDecoder):
    """Ministral 3 causal text model with default or YaRN rotary embeddings."""

    family = "ministral3"
    layer_class = _MinistralLayer

    def __init__(self, config):
        settings = {
            "vocab_size": 131072,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 34,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-5,
            **config,
        }
        if settings.get("hidden_act", "silu") not in ("silu", "gelu"):
            raise ValueError("Standalone Ministral 3 supports SiLU or GELU")
        if settings.get("rope_parameters") is None:
            settings["rope_parameters"] = {
                "rope_type": "yarn",
                "rope_theta": 1000000.0,
                "factor": 16.0,
                "original_max_position_embeddings": 16384,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "llama_4_scaling_beta": 0.1,
            }
        rope = dict(settings["rope_parameters"])
        beta = rope.pop("llama_4_scaling_beta", None)
        self.query_beta = beta
        self.original_context = None
        if beta is not None:
            if type(beta) not in (int, float) or not math.isfinite(beta) or beta < 0:
                raise ValueError("llama_4_scaling_beta must be nonnegative and finite")
            self.original_context = _positive_int(
                rope.get("original_max_position_embeddings"), "original_max_position_embeddings"
            )
        if rope.get("rope_type", rope.get("type")) == "default":
            rope.pop("original_max_position_embeddings", None)
        rope.pop("max_position_embeddings", None)
        settings["rope_parameters"] = rope
        super().__init__(settings)
        self.config = settings | config

    def rotary_embeddings(self, position_ids, dtype):
        cos, sin = super().rotary_embeddings(position_ids, dtype)
        gain = None
        if self.query_beta is not None:
            segment = position_ids // self.original_context
            gain = (1 + self.query_beta * segment.float().log1p())[:, None, :, None].to(dtype)
        return cos, sin, gain


class StandaloneMinistral(_StandaloneDecoder):
    """Ministral causal decoder with independent sliding and full attention layers."""

    family = "ministral"

    def __init__(self, config):
        settings = {"intermediate_size": 14336, "num_key_value_heads": 8, "sliding_window": 4096, **config}
        if settings.get("architectures") == ["MistralForCausalLM"]:
            settings["architectures"] = ["MinistralForCausalLM"]
        schedule = settings.pop("layer_types", None)
        super().__init__(settings)
        if schedule is not None:
            if len(schedule) != len(self.layer_windows) or any(
                kind not in ("full_attention", "sliding_attention") for kind in schedule
            ):
                raise ValueError("Ministral requires one full or sliding attention mode per layer")
            if "sliding_attention" in schedule and self.window is None:
                raise ValueError("Sliding attention requires a positive sliding_window")
            self.layer_windows = tuple(self.window if kind == "sliding_attention" else None for kind in schedule)
            self.mixed_windows = len(set(self.layer_windows)) > 1
            self.window = None if self.mixed_windows else self.layer_windows[0]
        self.config.update(config)
