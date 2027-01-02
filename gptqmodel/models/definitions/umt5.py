# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize standalone UMT5 encoders or the decoder for hidden-state extraction."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.t5.checkpoint import checkpoint_key
from .t5 import T5EncoderQModel, UMT5QModel


class UMT5FeaturesQModel(UMT5QModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=UMT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.umt5.UMT5Model",
        checkpoint_key_for_load=checkpoint_key,
    )
    lm_head = None


class UMT5EncoderQModel(T5EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=UMT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.umt5.UMT5EncoderModel",
        checkpoint_key_for_load=checkpoint_key,
    )
