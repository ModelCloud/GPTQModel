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
