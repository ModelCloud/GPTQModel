# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiMo V2's fused-projection text decoder and release checkpoint format."""

from .mimo_v2_flash import _MiMoV2Attention, _MiMoV2Layer, _MiMoV2TextDecoder


class _MiMoV2FusedAttention(_MiMoV2Attention):
    fused_qkv = True


class _MiMoV2FusedLayer(_MiMoV2Layer):
    attention_class = _MiMoV2FusedAttention


def _has_media(config):
    return any(config.get(key) is not None for key in (
        "audio_config", "vision_config", "vision_model_type", "audio_token_id", "image_token_id", "video_token_id",
    ))


def resolve_mimo_v2(config):
    if _has_media(config):
        from .mimo_v2_media import StandaloneMiMoV2Media

        return StandaloneMiMoV2Media
    return StandaloneMiMoV2


class _MiMoV2FusedDecoder(_MiMoV2TextDecoder):
    family = "mimo_v2"
    layer_class = _MiMoV2FusedLayer

    def __init__(self, config):
        if config.get("attention_projection_layout") != "fused_qkv":
            raise ValueError("Standalone MiMo V2 requires fused_qkv attention projections")
        if config.get("layer_types") is None and config.get("hybrid_layer_pattern") is None:
            raise ValueError("Standalone MiMo V2 requires an explicit attention schedule")
        super().__init__({
            "num_attention_heads": 128, "num_key_value_heads": 8, "n_routed_experts": 384,
            "attention_value_scale": 0.612, "rope_theta": 10_000_000, **config,
        })
        tp = self.config["num_key_value_heads"]
        self.fp8_row_segments = {}
        self.fp8_row_orders = {}
        # The release stores rank-local Q, K, and V rows together. Packed
        # checkpoints use one canonical Q/K/V split after the fused projection.
        for index, layer in enumerate(self.model.layers):
            sizes = layer.self_attn.qkv_sizes
            heads, kv_heads, _, _ = self.config["attention_dimensions"][layer.self_attn.kind]
            if heads % tp or kv_heads % tp:
                raise ValueError("MiMo V2 Q and KV heads must divide the release tensor-parallel layout")
            widths = tuple(size // tp for size in sizes)
            rank_rows = sum(widths)
            name = f"model.layers.{index}.self_attn.qkv_proj.weight"
            self.fp8_row_segments[name] = rank_rows
            self.fp8_row_orders[name] = tuple(
                (offset * tp + rank * width, rank * rank_rows + offset, width)
                for offset, width in zip((0, widths[0], widths[0] + widths[1]), widths)
                for rank in range(tp)
            )


class StandaloneMiMoV2(_MiMoV2FusedDecoder):
    def __init__(self, config):
        if _has_media(config):
            raise ValueError("Standalone MiMo V2 text decoding requires a checkpoint without audio or vision encoders")
        super().__init__(config)
