# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Canary's prompted text decoder with dense FastConformer features."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.canary.checkpoint import checkpoint_key
from .speech_to_text import Speech2TextQModel


class CanaryQModel(Speech2TextQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.canary.configuration.CanaryConfig",
        model_class="gptqmodel.models.ports.canary.modeling.CanaryForConditionalGeneration",
        processor_class="gptqmodel.models.ports.canary.processing.CanaryProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    calibration_device_modules = (
        "model.encoder", "model.decoder.token_embedding",
        "model.decoder.position_embedding", "model.decoder.embedding_layernorm",
    )
