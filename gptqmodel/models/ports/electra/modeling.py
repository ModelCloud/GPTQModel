# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.bert_layers import BertPredictionTransform
from gptqmodel_torch.execution_traits import Objective

from ..bert_decoders.configuration import ElectraConfig
from ..bert_decoders.modeling import _Backbone
from ..native.gpt2.modeling_gpt2 import GPT2SequenceSummary
from ..native.roberta.modeling_roberta import RobertaClassificationHead, RobertaModelBase
from ..runtime import (
    GenericForQuestionAnswering,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output


class ElectraModel(_Backbone):
    config_class = ElectraConfig
    base_model_prefix = "electra"

    def __init__(self, config):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional ELECTRA requires an encoder without cross-attention")
        super().__init__(config)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )


class ElectraModelBase(RobertaModelBase):
    config_class = ElectraConfig
    base_model_prefix = "electra"

    def __init__(self, config):
        super().__init__(config)
        self.electra = ElectraModel(config)

    def get_input_embeddings(self):
        return self.electra.get_input_embeddings()


class ElectraForMaskedLM(ElectraModelBase):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {"generator_lm_head.weight": "electra.embeddings.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.generator_predictions = BertPredictionTransform(
            config.hidden_size, config.embedding_size, config.layer_norm_eps, ACT2FN["gelu"]
        )
        self.generator_lm_head = nn.Linear(config.embedding_size, config.vocab)
        self.post_init()

    def get_output_embeddings(self):
        return self.generator_lm_head

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.electra(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.generator_lm_head(self.generator_predictions(encoded.last_hidden_state))
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ElectraClassificationHead(RobertaClassificationHead):
    def forward(self, x):
        hidden = nn.functional.gelu(self.dense(self.dropout(x[:, 0])))
        return self.out_proj(self.dropout(hidden))


class ElectraForSequenceClassification(ElectraModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self.classifier = ElectraClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.electra(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(encoded.last_hidden_state)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            logits=logits, loss=loss, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ElectraForPreTraining(ElectraModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.discriminator_predictions = nn.Sequential()
        self.discriminator_predictions.add_module("dense", nn.Linear(config.hidden_size, config.hidden_size))
        self.discriminator_predictions.add_module("activation", ACT2FN[config.hidden_act])
        self.discriminator_predictions.add_module("dense_prediction", nn.Linear(config.hidden_size, 1))
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.electra(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.discriminator_predictions(encoded.last_hidden_state).squeeze(-1)
        loss = None
        if labels is not None:
            targets = labels.to(logits)
            if attention_mask is None:
                loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            else:
                active = attention_mask == 1
                loss = nn.functional.binary_cross_entropy_with_logits(logits[active], targets[active])
        return TokenClassifierOutput(
            logits=logits, loss=loss, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ElectraForTokenClassification(ElectraModelBase):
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
        encoded = self.electra(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class ElectraForQuestionAnswering(GenericForQuestionAnswering, RobertaModelBase):
    objective = Objective.QUESTION_ANSWERING
    config_class = ElectraConfig
    base_model_prefix = "electra"
    base_model_class = ElectraModel

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, start_positions=start_positions,
            end_positions=end_positions, **kwargs,
        )


class ElectraForMultipleChoice(ElectraModelBase):
    def __init__(self, config):
        super().__init__(config)
        if config.summary_type not in {"first", "last", "mean", "cls_index"}:
            raise ValueError(f"Unsupported ELECTRA summary type {config.summary_type!r}")
        self.sequence_summary = GPT2SequenceSummary(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        encoded = self.electra(**inputs, **kwargs)
        scores = self.classifier(self.sequence_summary(encoded.last_hidden_state))
        return multiple_choice_output(scores, choices, encoded, labels)
