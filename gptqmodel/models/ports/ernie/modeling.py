# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..bert_decoders.configuration import ErnieConfig
from ..bert_decoders.modeling import BertPredictionHead, _Backbone
from ..native.roberta.modeling_roberta import RobertaModelBase, RobertaPooler
from ..runtime import (
    BaseModelOutputWithPoolingAndCrossAttentions,
    GenericForQuestionAnswering,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
)
from ..runtime.loss import ForSequenceClassificationLoss, aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output


class ErnieModel(_Backbone):
    config_class = ErnieConfig
    base_model_prefix = "ernie"

    def __init__(self, config, add_pooling_layer=True):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional ERNIE requires an encoder without cross-attention")
        super().__init__(config)
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, task_type_ids=None,
                position_ids=None, inputs_embeds=None, **kwargs):
        encoded = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            task_type_ids=task_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        hidden = encoded.last_hidden_state
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=hidden, pooler_output=self.pooler(hidden) if self.pooler is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
            cross_attentions=encoded.cross_attentions,
        )


class ErnieModelBase(RobertaModelBase):
    config_class = ErnieConfig
    base_model_prefix = "ernie"

    def __init__(self, config, add_pooling_layer=False):
        super().__init__(config)
        self.ernie = ErnieModel(config, add_pooling_layer=add_pooling_layer)

    def get_input_embeddings(self):
        return self.ernie.get_input_embeddings()


class ErnieForMaskedLM(ErnieModelBase):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "ernie.embeddings.token_embedding.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }

    def __init__(self, config):
        super().__init__(config)
        self.cls = nn.Module()
        self.cls.predictions = BertPredictionHead(config, with_transform=True)
        self.post_init()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, task_type_ids=None,
                position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.ernie(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            task_type_ids=task_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.cls.predictions(encoded.last_hidden_state)
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class _ErnieClassifier(ErnieModelBase):
    def __init__(self, config, add_pooling_layer):
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        self.num_labels = config.num_labels
        self.dropout = nn.Dropout(
            config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        )
        self.classifier = nn.Linear(config.hidden_size, self.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, task_type_ids=None,
                position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.ernie(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            task_type_ids=task_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        return self._classify(encoded, labels)


class ErnieForSequenceClassification(_ErnieClassifier):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.pooler_output))
        return SequenceClassifierOutput(
            logits=logits, loss=ForSequenceClassificationLoss(labels, logits, self.config) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ErnieForTokenClassification(_ErnieClassifier):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=False)

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ErnieForQuestionAnswering(GenericForQuestionAnswering, RobertaModelBase):
    objective = Objective.QUESTION_ANSWERING
    config_class = ErnieConfig
    base_model_prefix = "ernie"

    def _build_base_model(self, config):
        if config.num_labels != 2:
            raise ValueError("ERNIE question answering requires two labels for start and end positions")
        return ErnieModel(config, add_pooling_layer=False)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, task_type_ids=None,
                position_ids=None, inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            task_type_ids=task_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds,
            start_positions=start_positions, end_positions=end_positions, **kwargs,
        )


class ErnieForMultipleChoice(ErnieModelBase):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.dropout = nn.Dropout(
            config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        )
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, task_type_ids=None,
                position_ids=None, inputs_embeds=None, labels=None, **kwargs):
        # ERNIE also accepts task IDs in flattened candidate order.
        tokens = input_ids if input_ids is not None else inputs_embeds
        if task_type_ids is not None and task_type_ids.ndim == 2 and tokens is not None and tokens.ndim >= 3:
            if task_type_ids.shape != (tokens.shape[0] * tokens.shape[1], tokens.shape[2]):
                raise ValueError("task_type_ids must supply one ID per candidate token")
            task_type_ids = task_type_ids.reshape(tokens.shape[:3])
        choices, inputs = flatten_choices(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, task_type_ids=task_type_ids,
        )
        encoded = self.ernie(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        return multiple_choice_output(scores, choices, encoded, labels)


class ErnieForNextSentencePrediction(ErnieModelBase):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.cls = nn.Module()
        self.cls.seq_relationship = nn.Linear(config.hidden_size, 2)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, task_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.ernie(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            task_type_ids=task_type_ids, position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.cls.seq_relationship(encoded.pooler_output)
        return SequenceClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
