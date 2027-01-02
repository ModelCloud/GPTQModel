# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..bert_decoders.configuration import BertConfig
from ..bert_decoders.modeling import BertPredictionHead
from ..native.roberta.modeling_roberta import RobertaModel, RobertaModelBase
from ..runtime import (
    MaskedLMOutput,
    ModelOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output


class BertModel(RobertaModel):
    config_class = BertConfig
    base_model_prefix = "bert"

    def __init__(self, config, add_pooling_layer=True):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional BERT requires an encoder without cross-attention")
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        self.embeddings.position_embeddings.padding_idx = None

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        # BERT counts positions from zero, including padding, independently of token IDs.
        if position_ids is None:
            tokens = input_ids if input_ids is not None else inputs_embeds
            if tokens is None:
                raise ValueError("BERT requires input_ids or inputs_embeds")
            position_ids = self.embeddings.position_ids[:, :tokens.shape[1]]
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )


class BertModelBase(RobertaModelBase):
    backbone_class = BertModel
    config_class = BertConfig
    base_model_prefix = "bert"

    def __init__(self, config, *, add_pooling_layer=True):
        super().__init__(config)
        setattr(self, self.base_model_prefix, self.backbone_class(config, add_pooling_layer=add_pooling_layer))

    def get_input_embeddings(self):
        return self.base_model.get_input_embeddings()


class BertForMultipleChoice(BertModelBase):
    def __init__(self, config):
        super().__init__(config)
        dropout = config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        encoded = self.base_model(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        return multiple_choice_output(scores, choices, encoded, labels)


class BertForQuestionAnswering(BertModelBase):
    objective = Objective.QUESTION_ANSWERING
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=False)
        self.qa_outputs = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        encoded = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        spans = self.qa_outputs(encoded.last_hidden_state)
        start, end = (scores.contiguous() for scores in spans.unbind(-1))
        return QuestionAnsweringModelOutput(
            loss=self.loss_function(start, end, start_positions, end_positions, **kwargs),
            start_logits=start, end_logits=end, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class BertClassificationBase(BertModelBase):
    def __init__(self, config, *, add_pooling_layer):
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        dropout = config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        return self._classify(encoded, labels)


class BertForTokenClassification(BertClassificationBase):
    objective = Objective.TOKEN_CLASSIFICATION
    add_pooling_layer = False

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=self.add_pooling_layer)

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class BertForSequenceClassification(BertClassificationBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.pooler_output))
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class BertForNextSentencePrediction(BertModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.cls = nn.Module()
        self.cls.seq_relationship = nn.Linear(config.hidden_size, 2)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.cls.seq_relationship(encoded.pooler_output)
        return SequenceClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


@dataclass
class BertForPreTrainingOutput(ModelOutput):
    loss: torch.Tensor | None = None
    prediction_logits: torch.Tensor | None = None
    seq_relationship_logits: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class BertPredictionModelBase(BertModelBase):
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "bert.embeddings.token_embedding.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }

    def __init__(self, config, *, add_pooling_layer):
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        self.cls = nn.Module()
        self.cls.predictions = BertPredictionHead(config, with_transform=True)

    def get_output_embeddings(self):
        return self.cls.predictions.decoder


class BertForMaskedLM(BertPredictionModelBase):
    add_pooling_layer = False
    objective = Objective.MASKED_LM
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=self.add_pooling_layer)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.cls.predictions(encoded.last_hidden_state)
        return MaskedLMOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class BertForPreTraining(BertPredictionModelBase):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.cls.seq_relationship = nn.Linear(config.hidden_size, 2)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, next_sentence_label=None, **kwargs):
        encoded = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        predictions = self.cls.predictions(encoded.last_hidden_state)
        relationship = self.cls.seq_relationship(encoded.pooler_output)
        loss = None
        if labels is not None and next_sentence_label is not None:
            loss = aligned_cross_entropy(predictions, labels) + aligned_cross_entropy(relationship, next_sentence_label)
        return BertForPreTrainingOutput(
            loss=loss, prediction_logits=predictions, seq_relationship_logits=relationship,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
