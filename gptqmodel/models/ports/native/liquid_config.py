# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

from .decoder_geometry import DecoderGeometryOverrides, InferredHeadDim


class LiquidAttentionConfig(InferredHeadDim):
    """Resolve per-layer geometry and checkpoint gating options before building the decoder."""

    geometry_fields = (*DecoderGeometryOverrides.geometry_fields, "num_attention_heads_per_layer", "gating", "use_attention_gate")

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.num_attention_heads_per_layer is None:
            self.num_attention_heads_per_layer = [self.num_attention_heads] * self.num_hidden_layers
        gate = self.gating
        enabled = getattr(self, "use_attention_gate", gate)
        self.attention_gate_mode = ("per-element" if gate == "per-element" else "per-head") if enabled else None


class LiquidFeedForwardConfig(DecoderGeometryOverrides):
    width_fields = ("intermediate_size", "block_auto_adjust_ff_dim", "block_multiple_of", "block_ffn_dim_multiplier")
    geometry_fields = (*DecoderGeometryOverrides.geometry_fields, *width_fields)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        width = self.intermediate_size
        if self.block_auto_adjust_ff_dim:
            width = int(int(2 * width / 3) * self.block_ffn_dim_multiplier)
            width = math.ceil(width / self.block_multiple_of) * self.block_multiple_of
        self.ffn_width = width


class LiquidDecoderConfig(LiquidAttentionConfig, LiquidFeedForwardConfig):
    geometry_fields = (*LiquidAttentionConfig.geometry_fields, *LiquidFeedForwardConfig.width_fields)


def normalize_liquid_decoder_config(config):
    """Derive Liquid decoder attributes for configs built outside the vendored mixin.

    Stock ``transformers`` Liquid configs (for example ``Lfm3Config``) expose the
    checkpoint fields but not the derived values ``LiquidDecoderConfig`` computes
    in ``__post_init__``.  Users construct the port from ``AutoConfig``, so fill
    the same values at the port boundary.  Already-normalized configs are left
    untouched.
    """
    if getattr(config, "head_dim", None) is None:
        config.head_dim = config.hidden_size // config.num_attention_heads
    if getattr(config, "num_attention_heads_per_layer", None) is None:
        config.num_attention_heads_per_layer = [config.num_attention_heads] * config.num_hidden_layers
    if not hasattr(config, "attention_bias"):
        config.attention_bias = False
    if not hasattr(config, "use_sandwich_norm"):
        config.use_sandwich_norm = False
    if getattr(config, "norm_eps", None) is None:
        config.norm_eps = getattr(config, "rms_norm_eps", 1e-5)
    if getattr(config, "attention_gate_mode", None) is None:
        gate = getattr(config, "gating", False)
        enabled = getattr(config, "use_attention_gate", gate)
        config.attention_gate_mode = ("per-element" if gate == "per-element" else "per-head") if enabled else None
    if not hasattr(config, "ffn_width"):
        width = config.intermediate_size
        if getattr(config, "block_auto_adjust_ff_dim", False):
            width = int(int(2 * width / 3) * getattr(config, "block_ffn_dim_multiplier", 1.0))
            multiple = getattr(config, "block_multiple_of", 256)
            width = math.ceil(width / multiple) * multiple
        config.ffn_width = width
    return config
