# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load LongT5 encoders and quantize their shared T5 decoder architecture."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.t5.checkpoint import checkpoint_key
from .t5 import T5QModel, T5SharedHeadCheckpointLoader


class LongT5QModel(T5QModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = T5SharedHeadCheckpointLoader(
        config_class="gptqmodel.models.ports.longt5.configuration.LongT5Config",
        model_class="gptqmodel.models.ports.longt5.modeling.LongT5ForConditionalGeneration",
        checkpoint_key_for_load=checkpoint_key,
    )


class LongT5FeaturesQModel(LongT5QModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=LongT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.longt5.modeling.LongT5Model",
        checkpoint_key_for_load=checkpoint_key,
    )
    lm_head = None
