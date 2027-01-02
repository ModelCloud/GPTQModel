# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.execution_traits import Objective

from ..bert_decoders.configuration import CamembertConfig
from ..native.roberta.modeling_roberta import (
    RobertaForMaskedLM,
    RobertaForMultipleChoice,
    RobertaForQuestionAnswering,
    RobertaForSequenceClassification,
    RobertaForTokenClassification,
    RobertaModel,
)


class CamembertModel(RobertaModel):
    config_class = CamembertConfig


class CamembertForMaskedLM(RobertaForMaskedLM):
    objective = Objective.MASKED_LM
    config_class = CamembertConfig


class CamembertForSequenceClassification(RobertaForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = CamembertConfig


class CamembertForTokenClassification(RobertaForTokenClassification):
    objective = Objective.TOKEN_CLASSIFICATION
    config_class = CamembertConfig


class CamembertForQuestionAnswering(RobertaForQuestionAnswering):
    objective = Objective.QUESTION_ANSWERING
    config_class = CamembertConfig


class CamembertForMultipleChoice(RobertaForMultipleChoice):
    config_class = CamembertConfig
