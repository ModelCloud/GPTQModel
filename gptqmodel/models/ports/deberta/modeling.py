# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


from ..deberta_v2.modeling import (
    DebertaV2Config,
    DebertaV2ForMaskedLM,
    DebertaV2ForQuestionAnswering,
    DebertaV2ForSequenceClassification,
    DebertaV2ForTokenClassification,
    DebertaV2Model,
)


class DebertaConfig(DebertaV2Config):
    model_type = "deberta"
    vocab_size: int = 50265
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12


class DebertaModel(DebertaV2Model):
    config_class = DebertaConfig

    def __init__(self, config):
        if getattr(config, "talking_head", False):
            raise ValueError("DeBERTa talking-head attention is unsupported")
        super().__init__(config)


class DebertaForMaskedLM(DebertaV2ForMaskedLM):
    config_class = DebertaConfig
    encoder_class = DebertaModel


class DebertaForSequenceClassification(DebertaV2ForSequenceClassification):
    config_class = DebertaConfig
    encoder_class = DebertaModel


class DebertaForTokenClassification(DebertaV2ForTokenClassification):
    config_class = DebertaConfig
    encoder_class = DebertaModel


class DebertaForQuestionAnswering(DebertaV2ForQuestionAnswering):
    config_class = DebertaConfig
    encoder_class = DebertaModel
