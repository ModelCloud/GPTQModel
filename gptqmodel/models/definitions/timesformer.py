# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize TimeSformer classifier encoder blocks."""

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.timesformer.checkpoint import checkpoint_key
from .vit import ViTQModel


class TimesformerQModel(ViTQModel):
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
        "post_attention_layernorm:!": (),
        "mlp": ("up:5", "down:6"),
    }]
