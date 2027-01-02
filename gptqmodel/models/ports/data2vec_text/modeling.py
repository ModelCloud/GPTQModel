# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..bert_decoders.configuration import Data2VecTextConfig
from ..native.roberta.modeling_roberta import RobertaClassificationHead, RobertaLMHead, RobertaModel, RobertaModelBase
from ..runtime import (
    GenericForQuestionAnswering,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output


class Data2VecTextModel(RobertaModel):
    config_class = Data2VecTextConfig
    base_model_prefix = "data2vec_text"


class Data2VecTextModelBase(RobertaModelBase):
    config_class = Data2VecTextConfig
    base_model_prefix = "data2vec_text"

    def __init__(self, config, add_pooling_layer=False):
        super().__init__(config)
        self.data2vec_text = Data2VecTextModel(config, add_pooling_layer=add_pooling_layer)

    def get_input_embeddings(self):
        return self.data2vec_text.get_input_embeddings()


class Data2VecTextForMaskedLM(Data2VecTextModelBase):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {
        "lm_head.decoder.weight": "data2vec_text.embeddings.token_embedding.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(self, config):
        super().__init__(config)
        self.lm_head = RobertaLMHead(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.data2vec_text(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.lm_head(encoded.last_hidden_state)
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class Data2VecTextForSequenceClassification(Data2VecTextModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self.classifier = RobertaClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.data2vec_text(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(encoded.last_hidden_state)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            logits=logits, loss=loss, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class Data2VecTextForTokenClassification(Data2VecTextModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self.dropout = nn.Dropout(
            config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        )
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.data2vec_text(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class Data2VecTextForQuestionAnswering(GenericForQuestionAnswering, RobertaModelBase):
    objective = Objective.QUESTION_ANSWERING
    config_class = Data2VecTextConfig
    base_model_prefix = "data2vec_text"

    def _build_base_model(self, config):
        return Data2VecTextModel(config, add_pooling_layer=False)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, start_positions=start_positions,
            end_positions=end_positions, **kwargs,
        )


class Data2VecTextForMultipleChoice(Data2VecTextModelBase):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, token_type_ids=None, attention_mask=None, labels=None,
                position_ids=None, inputs_embeds=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        encoded = self.data2vec_text(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        return multiple_choice_output(scores, choices, encoded, labels)
