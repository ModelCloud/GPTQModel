# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""UMT5 variants with per-layer relative biases."""

from .configuration import UMT5Config
from .modeling import T5EncoderModel, T5Model
from .qa import T5ForQuestionAnswering
from .sequence_classification import T5ForSequenceClassification
from .token_classification import T5ForTokenClassification


class UMT5Model(T5Model):
    config_class = UMT5Config


class UMT5EncoderModel(T5EncoderModel):
    config_class = UMT5Config


class UMT5ForSequenceClassification(T5ForSequenceClassification):
    config_class = UMT5Config


class UMT5ForTokenClassification(T5ForTokenClassification):
    config_class = UMT5Config


class UMT5ForQuestionAnswering(T5ForQuestionAnswering):
    config_class = UMT5Config
