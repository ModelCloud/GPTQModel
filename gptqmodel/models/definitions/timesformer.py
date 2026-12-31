# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize TimeSformer encoder blocks."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.timesformer.checkpoint import checkpoint_key, feature_key
from .vit import ViTQModel


class TimesformerQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.timesformer.configuration.TimesformerConfig",
        model_class="gptqmodel.models.ports.timesformer.modeling.TimesformerForVideoClassification",
        processor_class="gptqmodel.models.ports.videomae.processing.VideoMAEProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.VIDEO_CLASSIFICATION]
    calibration_device_modules = ("timesformer.embedder",)
    module_tree = ["timesformer", "encoder", "layers", "#", {
        "temporal_layernorm:!": (),
        "temporal_attn": ("fused_qkv:0", "out:1"),
        "": ("temporal_projection:2",),
        "input_layernorm:!": (),
        "self_attn": ("fused_qkv:3", "out:4"),
        "post_attn_layernorm:!": (),
        "mlp": ("up:5", "down:6"),
    }]


class TimesformerFeaturesQModel(TimesformerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = replace(
        TimesformerQModel.loader,
        model_class="gptqmodel.models.ports.timesformer.modeling.TimesformerModel",
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = staticmethod(feature_key)
    modality = []
    calibration_device_modules = ("embedder",)
    lm_head = "final_layernorm"
    module_tree = TimesformerQModel.module_tree[1:]
