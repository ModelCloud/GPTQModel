# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.bert_layers import RemBertPredictionHead
from gptqmodel_torch.execution_traits import Objective

from ..bert.checkpoint import checkpoint_key
from ..bert_decoders.configuration import RemBertConfig
from ..bert_decoders.modeling import _Backbone
from ..native.roberta.modeling_roberta import RobertaModelBase, RobertaPooler
from ..runtime import (
    BaseModelOutputWithPoolingAndCrossAttentions,
    GenericForQuestionAnswering,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output


class RemBertModel(_Backbone):
    config_class = RemBertConfig
    base_model_prefix = "rembert"

    def __init__(self, config, add_pooling_layer=True):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("RemBERT features require a bidirectional encoder without cross-attention")
        super().__init__(config)
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(name): value for name, value in state_dict.items()}

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        encoded = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        x = encoded.last_hidden_state
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=x, pooler_output=self.pooler(x) if self.pooler is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RemBertTaskModel(RobertaModelBase):
    config_class = RemBertConfig
    base_model_prefix = "rembert"

    def __init__(self, config, *, add_pooling_layer):
        super().__init__(config)
        self.rembert = RemBertModel(config, add_pooling_layer=add_pooling_layer)

    def get_input_embeddings(self):
        return self.rembert.get_input_embeddings()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.rembert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        return self._predict(encoded, labels)


class RemBertForMaskedLM(RemBertTaskModel):
    objective = Objective.MASKED_LM

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=False)
        self.cls = nn.Module()
        self.cls.predictions = RemBertPredictionHead(
            config.hidden_size, config.output_embedding_size, config.layer_norm_eps,
            ACT2FN[config.hidden_act], config.vocab,
        )
        self.post_init()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    def _predict(self, encoded, labels):
        logits = self.cls.predictions(encoded.last_hidden_state)
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RemBertClassificationBase(RemBertTaskModel):
    def __init__(self, config, *, add_pooling_layer):
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        self.dropout = nn.Dropout(config.classifier_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()


class RemBertForTokenClassification(RemBertClassificationBase):
    objective = Objective.TOKEN_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=False)

    def _predict(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RemBertForSequenceClassification(RemBertClassificationBase):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)

    def _predict(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.pooler_output))
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RemBertForQuestionAnswering(GenericForQuestionAnswering, RobertaModelBase):
    config_class = RemBertConfig
    base_model_prefix = "rembert"

    def _build_base_model(self, config):
        return RemBertModel(config, add_pooling_layer=False)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, start_positions=start_positions,
            end_positions=end_positions, **kwargs,
        )


class RemBertForMultipleChoice(RemBertTaskModel):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.dropout = nn.Dropout(config.classifier_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        encoded = self.rembert(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        return multiple_choice_output(scores, choices, encoded, labels)
