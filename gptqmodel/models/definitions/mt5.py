# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.t5.checkpoint import checkpoint_key
from .t5 import MT5QModel, T5EncoderQModel, T5SequenceClassificationQModel
from .t5_qa import T5QuestionAnsweringQModel
from .t5_token import T5TokenQModel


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


class MT5SequenceClassificationQModel(T5SequenceClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = replace(
        T5SequenceClassificationQModel.loader,
        config_class=MT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.mt5.MT5ForSequenceClassification",
    )
    module_tree = MT5QModel.module_tree


class MT5TokenQModel(T5TokenQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        T5TokenQModel.loader,
        config_class=MT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.mt5.MT5ForTokenClassification",
    )


class MT5QuestionAnsweringQModel(T5QuestionAnsweringQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = replace(
        T5QuestionAnsweringQModel.loader,
        config_class=MT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.mt5.MT5ForQuestionAnswering",
    )
    module_tree = MT5QModel.module_tree
