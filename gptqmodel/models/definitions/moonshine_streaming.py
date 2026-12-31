# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the Moonshine Streaming decoder while retaining the audio frontend."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.moonshine_streaming.checkpoint import checkpoint_key
from .moonshine import MoonshineQModel


class MoonshineStreamingQModel(MoonshineQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.moonshine_streaming.configuration.MoonshineStreamingConfig",
        model_class="gptqmodel.models.ports.moonshine_streaming.modeling.MoonshineStreamingForConditionalGeneration",
        processor_class="gptqmodel.models.ports.moonshine_streaming.processing.MoonshineStreamingProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    calibration_device_modules = (
        *MoonshineQModel.calibration_device_modules,
        "model.decoder.encoder_position_embedding",
        "model.decoder.encoder_projection",
    )
