# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .roberta import RobertaEncoderQModel, RobertaMaskedLMQModel, RobertaSequenceClassificationQModel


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


XLM_ROBERTA_TASKS = {
    "XLMRobertaForSequenceClassification": XLMRobertaSequenceClassificationQModel,
    "XLMRobertaModel": XLMRobertaEncoderQModel,
    "XLMRobertaForMaskedLM": XLMRobertaMaskedLMQModel,
}
