# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert.modeling import (
    BertForMaskedLM,
    BertForQuestionAnswering,
    BertForSequenceClassification,
    BertForTokenClassification,
)
from ..bert_decoders.configuration import RoCBertConfig
from ..bert_decoders.pooled import PooledBertEncoder


class RoCBertModel(PooledBertEncoder):
    config_class = RoCBertConfig
    base_model_prefix = "roc_bert"
    # The RoCBert output ABI includes an empty tuple when diagnostics are requested.
    empty_cross_attentions = ()

    def forward(self, input_ids=None, input_shape_ids=None, input_pronunciation_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, **kwargs):
        return super().forward(
            input_ids=input_ids, input_shape_ids=input_shape_ids, input_pronunciation_ids=input_pronunciation_ids,
            attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )


class RoCBertForMaskedLM(BertForMaskedLM):
    config_class = RoCBertConfig
    base_model_prefix = "roc_bert"
    backbone_class = RoCBertModel
    _tied_weights_keys = {
        **BertForMaskedLM._tied_weights_keys,
        "cls.predictions.decoder.weight": "roc_bert.embeddings.token_embedding.weight",
    }

    def forward(self, input_ids=None, input_shape_ids=None, input_pronunciation_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                encoder_hidden_states=None, encoder_attention_mask=None, labels=None, **kwargs):
        return super().forward(
            input_ids=input_ids, input_shape_ids=input_shape_ids, input_pronunciation_ids=input_pronunciation_ids,
            attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids,
            inputs_embeds=inputs_embeds, encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask, labels=labels, **kwargs,
        )


class _RoCBertClassificationInputs:
    config_class = RoCBertConfig
    base_model_prefix = "roc_bert"
    backbone_class = RoCBertModel

    def forward(self, input_ids=None, input_shape_ids=None, input_pronunciation_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        return super().forward(
            input_ids=input_ids, input_shape_ids=input_shape_ids, input_pronunciation_ids=input_pronunciation_ids,
            attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids,
            inputs_embeds=inputs_embeds, labels=labels, **kwargs,
        )


class RoCBertForSequenceClassification(_RoCBertClassificationInputs, BertForSequenceClassification):
    pass


class RoCBertForTokenClassification(_RoCBertClassificationInputs, BertForTokenClassification):
    pass


class RoCBertForQuestionAnswering(BertForQuestionAnswering):
    config_class = RoCBertConfig
    base_model_prefix = "roc_bert"
    backbone_class = RoCBertModel

    def forward(self, input_ids=None, input_shape_ids=None, input_pronunciation_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, input_shape_ids=input_shape_ids, input_pronunciation_ids=input_pronunciation_ids,
            attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids,
            inputs_embeds=inputs_embeds, start_positions=start_positions, end_positions=end_positions, **kwargs,
        )
