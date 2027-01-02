# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize standalone UMT5 encoders or the decoder for downstream tasks."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.t5.checkpoint import checkpoint_key, classification_checkpoint_key
from .t5 import T5EncoderQModel, T5SequenceClassificationQModel, UMT5QModel
from .t5_qa import T5QuestionAnsweringQModel
from .t5_token import T5TokenQModel, token_checkpoint_key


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


class UMT5SequenceClassificationQModel(T5SequenceClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=UMT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.umt5.UMT5ForSequenceClassification",
        checkpoint_key_for_load=classification_checkpoint_key,
    )


class UMT5TokenQModel(T5TokenQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=UMT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.umt5.UMT5ForTokenClassification",
        checkpoint_key_for_load=token_checkpoint_key,
    )


class UMT5QuestionAnsweringQModel(T5QuestionAnsweringQModel):
    TRAITS = frozenset({caps.TRAIT.ENCODER_DECODER})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=UMT5QModel.loader.config_class,
        model_class="gptqmodel.models.ports.t5.umt5.UMT5ForQuestionAnswering",
        checkpoint_key_for_load=checkpoint_key,
    )


def umt5_definition(architectures):
    """Select the same standalone task during config resolution and loading."""
    if architectures == ["UMT5ForQuestionAnswering"]:
        return UMT5QuestionAnsweringQModel
    if architectures == ["UMT5ForTokenClassification"]:
        return UMT5TokenQModel
    if architectures == ["UMT5ForSequenceClassification"]:
        return UMT5SequenceClassificationQModel
    if architectures == ["UMT5EncoderModel"]:
        return UMT5EncoderQModel
    if architectures == ["UMT5Model"]:
        return UMT5FeaturesQModel
    return None
