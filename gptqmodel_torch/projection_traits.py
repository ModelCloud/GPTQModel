# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate checkpoint defaults to independently configurable projection properties."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class PackedShardTraits:
    """Logical tile boundaries and side-table ownership for tensor sharding."""

    input_tile: int
    output_tile: int
    words_per_column: int = 1
    permuted_scales: bool = False
    indexed_escapes: bool = False
    scalar_exponent: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ProjectionTraits:
    qkv_bias: bool
    output_bias: bool
    per_head_qk_norm: bool

    def __post_init__(self):
        if any(type(v) is not bool for v in (self.qkv_bias, self.output_bias, self.per_head_qk_norm)):
            raise TypeError("Projection traits must be boolean")


# Defaults for existing checkpoints that do not declare their projection layout.
_QKV_ONLY = frozenset(("dream", "mimo", "qwen2", "qwen2_moe"))
_NO_OUT_BIAS = _QKV_ONLY | {
    "helium", "stablelm", "glm", "glm4", "glm4_moe", "solar_open2", "mimo_v2", "mimo_v2_flash",
}
_NORMALIZED = frozenset((
    "qwen3", "marin", "qwen3_moe", "mellum", "apertus", "apertus1p5_text", "doge", "dots1", "lfm3",
    "flint", "klear", "hy_v3", "brumby",
))
_TILED = frozenset(("dory", "k2_horizon", "laguna", "mimo_v2", "mimo_v2_flash", "minicpm3", "minicpm5_moe", "zaya"))


def projection_traits(config, index=None):
    layout = config.get("projection_traits")
    if isinstance(layout, (list, tuple)):
        if len(layout) != config["layers_hidden"]:
            raise ValueError("Expected one projection layout per decoder layer")
        if index is None:
            raise ValueError("Layer-specific projection traits require a layer index")
        layout = layout[index]
    if layout is not None:
        return layout if isinstance(layout, ProjectionTraits) else ProjectionTraits(**layout)
    family = config.get("model_type")
    bias = family in _QKV_ONLY or config.get("attention_bias", False)
    out = bias and family not in _NO_OUT_BIAS
    if family in ("seed_oss", "recurrent_gemma"):
        out = config.get("attention_out_bias", False)
    norm = config.get("use_qk_norm", False) if family in ("glm4_moe", "solar_open2") else family in _NORMALIZED
    return ProjectionTraits(qkv_bias=bool(bias), output_bias=bool(out), per_head_qk_norm=bool(norm))


def tile_projection_rows(config):
    """Tiling is a model-wide execution choice independent of the weight layout."""
    value = config.get("tile_projection_rows", config.get("model_type") in _TILED)
    if type(value) is not bool:
        raise TypeError("tile_projection_rows must be boolean")
    return value
