# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .roberta import (
    RobertaEncoderQModel,
    RobertaMaskedLMQModel,
    RobertaMultipleChoiceQModel,
    RobertaQuestionAnsweringQModel,
    RobertaSequenceClassificationQModel,
    RobertaTokenClassificationQModel,
)


class XLMRobertaEncoderQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        config_class="gptqmodel.models.ports.bert_decoders.configuration.XLMRobertaConfig",
        model_class="gptqmodel.models.ports.xlm_roberta.modeling.XLMRobertaModel",
    )


class XLMRobertaMaskedLMQModel(RobertaMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.xlm_roberta.modeling.XLMRobertaForMaskedLM",
    )


class XLMRobertaSequenceClassificationQModel(RobertaSequenceClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.xlm_roberta.modeling.XLMRobertaForSequenceClassification",
    )


class XLMRobertaTokenClassificationQModel(RobertaTokenClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.xlm_roberta.modeling.XLMRobertaForTokenClassification",
    )


class XLMRobertaQuestionAnsweringQModel(RobertaQuestionAnsweringQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.xlm_roberta.modeling.XLMRobertaForQuestionAnswering",
    )


class XLMRobertaMultipleChoiceQModel(RobertaMultipleChoiceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        XLMRobertaEncoderQModel.loader,
        model_class="gptqmodel.models.ports.xlm_roberta.modeling.XLMRobertaForMultipleChoice",
    )


XLM_ROBERTA_TASKS = {
    "XLMRobertaForMultipleChoice": XLMRobertaMultipleChoiceQModel,
    "XLMRobertaForQuestionAnswering": XLMRobertaQuestionAnsweringQModel,
    "XLMRobertaForTokenClassification": XLMRobertaTokenClassificationQModel,
    "XLMRobertaForSequenceClassification": XLMRobertaSequenceClassificationQModel,
    "XLMRobertaModel": XLMRobertaEncoderQModel,
    "XLMRobertaForMaskedLM": XLMRobertaMaskedLMQModel,
}
