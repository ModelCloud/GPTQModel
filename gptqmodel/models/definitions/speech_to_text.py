# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the Speech2Text decoder with acoustic features and target tokens."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.speech_to_text.checkpoint import checkpoint_key
from .moonshine import MoonshineQModel


class Speech2TextQModel(MoonshineQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.speech_to_text.configuration.Speech2TextConfig",
        model_class="gptqmodel.models.ports.speech_to_text.modeling.Speech2TextForConditionalGeneration",
        processor_class="gptqmodel.models.ports.speech_to_text.processing.Speech2TextProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    calibration_device_modules = ("model.encoder", "model.decoder.token_embedding")
    module_tree = [*MoonshineQModel.module_tree[:-1], {
        **MoonshineQModel.module_tree[-1], "mlp": ("up:0", "down:1"),
    }]
