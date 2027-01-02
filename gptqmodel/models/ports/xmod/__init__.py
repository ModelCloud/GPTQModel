# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bidirectional X-MOD with per-example language adapters."""

import torch
from torch import nn

from ..bert_decoders.configuration import XmodConfig
from ..bert_decoders.modeling import _Backbone
from ..native.roberta.modeling_roberta import (
    RobertaClassificationHead,
    RobertaForMaskedLM,
    RobertaForQuestionAnswering,
    RobertaForSequenceClassification,
    RobertaForTokenClassification,
    RobertaLMHead,
    RobertaModelBase,
    RobertaPooler,
)
from ..runtime import BaseModelOutputWithPooling, can_return_tuple


class XmodModel(_Backbone):
    config_class = XmodConfig
    base_model_prefix = "roberta"
    no_split_modules = ["AdapterLayer"]

    def __init__(self, config, add_pooling_layer=True):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("X-MOD encoder checkpoints require bidirectional self-attention")
        if config.default_language is not None and config.default_language not in config.languages:
            raise ValueError("X-MOD default_language must name a configured adapter")
        super().__init__(config)
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, lang_ids=None, **kwargs):
        tokens = input_ids if input_ids is not None else inputs_embeds
        if lang_ids is not None and tokens is not None:
            # Tensor calibration batches stack per-example IDs as a column.
            if lang_ids.ndim == 2 and lang_ids.shape[1] == 1:
                lang_ids = lang_ids.squeeze(1)
            if lang_ids.shape != tokens.shape[:1] or lang_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("X-MOD requires one integer language ID per example")
            if ((lang_ids < 0) | (lang_ids >= len(self.config.languages))).any():
                raise ValueError("X-MOD language ID outside configured adapters")
        encoded = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, lang_ids=lang_ids, **kwargs,
        )
        hidden = encoded.last_hidden_state
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden, pooler_output=self.pooler(hidden) if self.pooler is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class _XmodPrediction:
    config_class = XmodConfig
    no_split_modules = XmodModel.no_split_modules

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, lang_ids=None, labels=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, lang_ids=lang_ids, labels=labels, **kwargs,
        )


class XmodForMaskedLM(_XmodPrediction, RobertaForMaskedLM):
    def __init__(self, config):
        RobertaModelBase.__init__(self, config)
        self.roberta = XmodModel(config, add_pooling_layer=False)
        self.lm_head = RobertaLMHead(config)
        self.post_init()


class XmodForSequenceClassification(_XmodPrediction, RobertaForSequenceClassification):
    def __init__(self, config):
        RobertaModelBase.__init__(self, config)
        self.roberta = XmodModel(config, add_pooling_layer=False)
        self.classifier = RobertaClassificationHead(config)
        self.post_init()


class XmodForTokenClassification(_XmodPrediction, RobertaForTokenClassification):
    def __init__(self, config):
        RobertaModelBase.__init__(self, config)
        self.roberta = XmodModel(config, add_pooling_layer=False)
        probability = config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        self.dropout = nn.Dropout(probability)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()


class XmodForQuestionAnswering(RobertaForQuestionAnswering):
    config_class = XmodConfig
    no_split_modules = XmodModel.no_split_modules

    def __init__(self, config):
        RobertaModelBase.__init__(self, config)
        if config.labels != 2:
            raise ValueError("X-MOD question answering requires start and end scores")
        self.roberta = XmodModel(config, add_pooling_layer=False)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, lang_ids=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, lang_ids=lang_ids,
            start_positions=start_positions, end_positions=end_positions, **kwargs,
        )
