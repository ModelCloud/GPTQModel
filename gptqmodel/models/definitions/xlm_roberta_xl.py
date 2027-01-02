# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from .bert_decoders import XLMRobertaXLDecoderQModel
from .roberta import RobertaEncoderQModel


class XLMRobertaXLEncoderQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        config_class=XLMRobertaXLDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.XLMRobertaXLModel",
    )
    module_tree = XLMRobertaXLDecoderQModel.module_tree[1:]


class XLMRobertaXLMaskedLMQModel(XLMRobertaXLEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaXLEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.XLMRobertaXLForMaskedLM",
    )
    module_tree = XLMRobertaXLDecoderQModel.module_tree
    calibration_device_modules = ("roberta.embeddings",)
    lm_head = "lm_head.decoder"


class XLMRobertaXLSequenceClassificationQModel(XLMRobertaXLEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaXLEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.XLMRobertaXLForSequenceClassification",
    )
    module_tree = XLMRobertaXLDecoderQModel.module_tree
    calibration_device_modules = ("roberta.embeddings",)
    lm_head = "classifier.out_proj"


class XLMRobertaXLTokenClassificationQModel(XLMRobertaXLEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaXLEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.XLMRobertaXLForTokenClassification",
    )
    module_tree = XLMRobertaXLDecoderQModel.module_tree
    calibration_device_modules = ("roberta.embeddings",)
    lm_head = "classifier"


class XLMRobertaXLQuestionAnsweringQModel(XLMRobertaXLEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaXLEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.XLMRobertaXLForQuestionAnswering",
    )
    module_tree = XLMRobertaXLDecoderQModel.module_tree
    calibration_device_modules = ("roberta.embeddings",)
    lm_head = "qa_outputs"


class XLMRobertaXLMultipleChoiceQModel(XLMRobertaXLEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaXLEncoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roberta_prelayernorm.XLMRobertaXLForMultipleChoice",
    )
    module_tree = XLMRobertaXLDecoderQModel.module_tree
    calibration_device_modules = ("roberta.embeddings",)
    lm_head = "classifier"


def xlm_roberta_xl_definition(architectures, is_decoder=False, add_cross_attention=False):
    if is_decoder or add_cross_attention:
        return XLMRobertaXLDecoderQModel
    if architectures == ["XLMRobertaXLForMaskedLM"]:
        return XLMRobertaXLMaskedLMQModel
    if architectures == ["XLMRobertaXLForSequenceClassification"]:
        return XLMRobertaXLSequenceClassificationQModel
    if architectures == ["XLMRobertaXLForTokenClassification"]:
        return XLMRobertaXLTokenClassificationQModel
    if architectures == ["XLMRobertaXLForQuestionAnswering"]:
        return XLMRobertaXLQuestionAnsweringQModel
    if architectures == ["XLMRobertaXLForMultipleChoice"]:
        return XLMRobertaXLMultipleChoiceQModel
    if architectures == ["XLMRobertaXLModel"]:
        return XLMRobertaXLEncoderQModel
    return XLMRobertaXLDecoderQModel
