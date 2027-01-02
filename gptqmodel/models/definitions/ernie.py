# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import ErnieDecoderQModel


class ErnieEncoderQModel(ErnieDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=ErnieDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.ernie.modeling.ErnieModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    module_tree = ErnieDecoderQModel.module_tree[1:]
    lm_head = "pooler.dense"


class ErnieMaskedQModel(ErnieEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(ErnieEncoderQModel.loader, model_class="gptqmodel.models.ports.ernie.modeling.ErnieForMaskedLM")
    calibration_device_modules = ("ernie.embeddings",)
    module_tree = ErnieDecoderQModel.module_tree
    lm_head = "cls.predictions.decoder"


class ErnieSequenceQModel(ErnieEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ErnieEncoderQModel.loader, model_class="gptqmodel.models.ports.ernie.modeling.ErnieForSequenceClassification"
    )
    calibration_device_modules = ("ernie.embeddings",)
    module_tree = ErnieDecoderQModel.module_tree
    lm_head = "classifier"


class ErnieTokenQModel(ErnieSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ErnieEncoderQModel.loader, model_class="gptqmodel.models.ports.ernie.modeling.ErnieForTokenClassification"
    )


class ErnieQuestionAnsweringQModel(ErnieEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ErnieEncoderQModel.loader, model_class="gptqmodel.models.ports.ernie.modeling.ErnieForQuestionAnswering"
    )
    calibration_device_modules = ("ernie.embeddings",)
    module_tree = ErnieDecoderQModel.module_tree
    lm_head = "qa_outputs"


class ErnieMultipleChoiceQModel(ErnieSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ErnieEncoderQModel.loader, model_class="gptqmodel.models.ports.ernie.modeling.ErnieForMultipleChoice"
    )


class ErnieNextSentencePredictionQModel(ErnieSequenceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        ErnieEncoderQModel.loader, model_class="gptqmodel.models.ports.ernie.modeling.ErnieForNextSentencePrediction"
    )
    lm_head = "cls.seq_relationship"


def ernie_definition(architectures):
    if architectures == ["ErnieForNextSentencePrediction"]:
        return ErnieNextSentencePredictionQModel
    if architectures == ["ErnieForMultipleChoice"]:
        return ErnieMultipleChoiceQModel
    if architectures == ["ErnieForQuestionAnswering"]:
        return ErnieQuestionAnsweringQModel
    if architectures == ["ErnieForTokenClassification"]:
        return ErnieTokenQModel
    if architectures == ["ErnieForSequenceClassification"]:
        return ErnieSequenceQModel
    if architectures == ["ErnieForMaskedLM"]:
        return ErnieMaskedQModel
    if architectures == ["ErnieModel"]:
        return ErnieEncoderQModel
    return ErnieDecoderQModel
