# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the T5 decoder in native UDOP document understanding checkpoints."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import DecoderCheckpointLoader
from ..ports.udop.checkpoint import LAZY_CHECKPOINT_ALIASES, checkpoint_key, checkpoint_key_for_lazy_load
from .t5 import T5QModel


class UdopQModel(T5QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.udop.configuration.UdopConfig",
        model_class="gptqmodel.models.ports.udop.modeling.UdopForConditionalGeneration",
        processor_class="gptqmodel.models.ports.udop.processing.UdopProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)
    lazy_checkpoint_aliases = LAZY_CHECKPOINT_ALIASES
    require_load_processor = True
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_device_modules = ("encoder",)
