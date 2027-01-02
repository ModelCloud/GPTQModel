# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from .bert_decoders import CamembertDecoderQModel
from .roberta import (
    RobertaEncoderQModel,
    RobertaMaskedLMQModel,
    RobertaMultipleChoiceQModel,
    RobertaQuestionAnsweringQModel,
    RobertaSequenceClassificationQModel,
    RobertaTokenClassificationQModel,
)


class CamembertEncoderQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RobertaEncoderQModel.loader,
        config_class=CamembertDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.camembert.modeling.CamembertModel",
    )


class CamembertMaskedLMQModel(RobertaMaskedLMQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        CamembertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.camembert.modeling.CamembertForMaskedLM",
    )


class CamembertSequenceClassificationQModel(RobertaSequenceClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        CamembertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.camembert.modeling.CamembertForSequenceClassification",
    )


class CamembertTokenClassificationQModel(RobertaTokenClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        CamembertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.camembert.modeling.CamembertForTokenClassification",
    )


class CamembertQuestionAnsweringQModel(RobertaQuestionAnsweringQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        CamembertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.camembert.modeling.CamembertForQuestionAnswering",
    )


class CamembertMultipleChoiceQModel(RobertaMultipleChoiceQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        CamembertEncoderQModel.loader,
        model_class="gptqmodel.models.ports.camembert.modeling.CamembertForMultipleChoice",
    )
