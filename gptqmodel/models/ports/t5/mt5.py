# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.execution_traits import Objective

from .configuration import MT5Config
from .modeling import T5EncoderModel, T5Model
from .sequence_classification import T5ForSequenceClassification
from .token_classification import T5ForTokenClassification


class MT5Model(T5Model):
    config_class = MT5Config


class MT5EncoderModel(T5EncoderModel):
    config_class = MT5Config


class MT5ForSequenceClassification(T5ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = MT5Config


class MT5ForTokenClassification(T5ForTokenClassification):
    objective = Objective.TOKEN_CLASSIFICATION
    config_class = MT5Config
