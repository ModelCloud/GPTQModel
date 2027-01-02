# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.t5.checkpoint import checkpoint_key
from .t5 import MT5QModel, T5EncoderQModel


class MT5FeaturesQModel(MT5QModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=MT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.mt5.MT5Model",
        checkpoint_key_for_load=checkpoint_key,
    )
    lm_head = None


class MT5EncoderQModel(T5EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=MT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.mt5.MT5EncoderModel",
        checkpoint_key_for_load=checkpoint_key,
    )
