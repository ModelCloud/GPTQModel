# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.t5.checkpoint import checkpoint_key
from .t5 import T5QModel


class T5QuestionAnsweringQModel(T5QModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.t5.configuration.T5Config",
        model_class="gptqmodel.models.ports.t5.qa.T5ForQuestionAnswering",
        checkpoint_key_for_load=checkpoint_key,
    )
    lm_head = "qa_outputs"
