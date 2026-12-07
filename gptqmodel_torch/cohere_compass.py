# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed causal inference for separately saved Cohere Compass text checkpoints."""

from .cohere import _CohereAttention, _Layer
from .cohere2 import StandaloneCohere2
from .llama import _positive_int, _rope_config, _rotary
from .nn import apply_rotary


class _CompassAttention(_CohereAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.kind = config["layer_types"][index]

    def position_qk(self, q, k, rotations):
        tables = rotations.get(self.kind)
        if tables is None:
            return q, k
        return apply_rotary(q, *tables), apply_rotary(k, *tables)


class _CompassLayer(_Layer):
    attention_class = _CompassAttention


class StandaloneCohereCompassText(StandaloneCohere2):
    family = "cohere_compass_text"
    layer_class = _CompassLayer

    def __init__(self, config):
        config = dict(config)
        if config.get("layer_types") is None:
            count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
            config["layer_types"] = ["full_attention"] * count
        if config.get("logit_scale") is None:
            config["logit_scale"] = 1.0
        params = config.pop("rope_parameters", None) or {
            "sliding_attention": {"rope_type": "default", "rope_theta": 50000.0},
        }
        if not isinstance(params, dict):
            raise ValueError("Expected per-layer Compass rope_parameters")
        super().__init__(config)
        self.rotary_parameters = {}
        for kind in set(config["layer_types"]):
            entry = params.get(kind)
            if entry is None:
                continue
            entry = dict(entry)
            entry.pop("mrope_interleaved", None)
            sections = entry.pop("mrope_section", None)
            if sections and (
                not isinstance(sections, (list, tuple))
                or len(sections) != 3
                or any(type(n) is not int or n < 0 for n in sections)
            ):
                raise ValueError("mrope_section must declare three nonnegative section sizes")
            self.rotary_parameters[kind] = (_rope_config({**config, "rope_parameters": entry}), sections)
        self.config["rope_parameters"] = params

    def validate_position_ids(self, position_ids, batch, length):
        if position_ids.ndim == 3 and position_ids.shape[0] in (3, 4):
            position_ids = position_ids[0]
        super().validate_position_ids(position_ids, batch, length)

    def rotary_embeddings(self, position_ids, dtype):
        # Text tokens have equal temporal, height, and width positions by default.
        axes = position_ids[-3:] if position_ids.ndim == 3 else None
        tables = {}
        for kind, (rope, sections) in self.rotary_parameters.items():
            cos, sin = _rotary(axes[0] if axes is not None else position_ids, self.head_dim, rope, dtype)
            if axes is not None and sections:
                for axis in (1, 2):
                    axis_cos, axis_sin = _rotary(axes[axis], self.head_dim, rope, dtype)
                    for half in (0, self.head_dim // 2):
                        end = half + min(sections[axis] * 3, self.head_dim // 2)
                        cols = slice(half + axis, end, 3)
                        cos[..., cols], sin[..., cols] = axis_cos[..., cols], axis_sin[..., cols]
            tables[kind] = (cos, sin)
        return tables
