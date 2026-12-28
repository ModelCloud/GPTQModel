# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native declarations for projections and their additive residual operands."""

from collections.abc import Callable
from dataclasses import dataclass

from torch import nn


@dataclass(frozen=True)
class ResidualSource:
    """Observe a module input or branch output by layer-relative path."""

    module: str = ""
    output: bool = False


@dataclass(frozen=True)
class ResidualPath:
    """Describe a projection, its optional post-normalization, and its residual."""

    sources: tuple[ResidualSource, ...]
    multiplier: float = 1.0
    post_norm: str | None = None


_LAYER_INPUT = ResidualSource()
_POST_ATTENTION_INPUT = ResidualSource("post_attention_layernorm")
_ATTENTION_OUTPUT = ResidualSource("self_attn", output=True)


def sequential_residual_paths(_layer, *, multiplier=1.0, attention_projection="self_attn.out"):
    return {
        attention_projection: ResidualPath((_LAYER_INPUT,), multiplier),
        "mlp.down": ResidualPath((_POST_ATTENTION_INPUT,), multiplier),
    }


def parallel_residual_paths(_layer):
    return {
        "self_attn.out": ResidualPath((_LAYER_INPUT,)),
        "mlp.down": ResidualPath((_LAYER_INPUT, _ATTENTION_OUTPUT)),
    }


def postnorm_residual_paths(_layer, *, mlp_input="mlp"):
    return {
        "self_attn.out": ResidualPath((_LAYER_INPUT,), post_norm="post_attention_layernorm"),
        "mlp.down": ResidualPath((ResidualSource(mlp_input),), post_norm="post_feedforward_layernorm"),
    }


def lpcd_residual_paths(resolve):
    """Declare which residual paths this forward implements."""
    def declare(forward):
        forward.lpcd_residual_paths = resolve
        return forward

    return declare


@dataclass(frozen=True)
class GQALayout:
    norm_layout: str = "tokens_heads"
    interleaved: bool = False
    fused_qkv: str | None = None
    gated_query: bool = False
    clip_qkv: bool = False
    rotary_enabled: Callable[[nn.Module], bool] | None = None
    window: Callable[[nn.Module], int | None] | None = None


def lpcd_gqa(**options):
    """Declare how this attention forward transforms its affine Q, K, and V."""
    layout = GQALayout(**options)

    def declare(forward):
        forward.lpcd_gqa = layout
        return forward

    return declare
