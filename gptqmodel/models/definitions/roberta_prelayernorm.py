# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from .bert_decoders import RobertaPreLayerNormDecoderQModel
from .roberta import RobertaEncoderQModel


class RobertaPreLayerNormEncoderQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        config_class=RobertaPreLayerNormDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.RobertaPreLayerNormModel",
    )
    module_tree = RobertaPreLayerNormDecoderQModel.module_tree[1:]


class RobertaPreLayerNormMaskedLMQModel(RobertaPreLayerNormEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaPreLayerNormEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.RobertaPreLayerNormForMaskedLM",
    )
    module_tree = RobertaPreLayerNormDecoderQModel.module_tree
    calibration_device_modules = ("roberta_prelayernorm.embeddings",)
    lm_head = "lm_head.decoder"


class RobertaPreLayerNormSequenceClassificationQModel(RobertaPreLayerNormEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaPreLayerNormEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.RobertaPreLayerNormForSequenceClassification",
    )
    module_tree = RobertaPreLayerNormDecoderQModel.module_tree
    calibration_device_modules = ("roberta_prelayernorm.embeddings",)
    lm_head = "classifier.out_proj"


class RobertaPreLayerNormTokenClassificationQModel(RobertaPreLayerNormEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaPreLayerNormEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.RobertaPreLayerNormForTokenClassification",
    )
    module_tree = RobertaPreLayerNormDecoderQModel.module_tree
    calibration_device_modules = ("roberta_prelayernorm.embeddings",)
    lm_head = "classifier"


class RobertaPreLayerNormQuestionAnsweringQModel(RobertaPreLayerNormEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaPreLayerNormEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.RobertaPreLayerNormForQuestionAnswering",
    )
    module_tree = RobertaPreLayerNormDecoderQModel.module_tree
    calibration_device_modules = ("roberta_prelayernorm.embeddings",)
    lm_head = "qa_outputs"


class RobertaPreLayerNormMultipleChoiceQModel(RobertaPreLayerNormEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaPreLayerNormEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.RobertaPreLayerNormForMultipleChoice",
    )
    module_tree = RobertaPreLayerNormDecoderQModel.module_tree
    calibration_device_modules = ("roberta_prelayernorm.embeddings",)
    lm_head = "classifier"


def roberta_prelayernorm_definition(architectures, is_decoder=False, add_cross_attention=False):
    if is_decoder or add_cross_attention:
        return RobertaPreLayerNormDecoderQModel
    if architectures == ["RobertaPreLayerNormForMultipleChoice"]:
        return RobertaPreLayerNormMultipleChoiceQModel
    if architectures == ["RobertaPreLayerNormForQuestionAnswering"]:
        return RobertaPreLayerNormQuestionAnsweringQModel
    if architectures == ["RobertaPreLayerNormForTokenClassification"]:
        return RobertaPreLayerNormTokenClassificationQModel
    if architectures == ["RobertaPreLayerNormForSequenceClassification"]:
        return RobertaPreLayerNormSequenceClassificationQModel
    if architectures == ["RobertaPreLayerNormForMaskedLM"]:
        return RobertaPreLayerNormMaskedLMQModel
    if architectures == ["RobertaPreLayerNormModel"]:
        return RobertaPreLayerNormEncoderQModel
    return RobertaPreLayerNormDecoderQModel
