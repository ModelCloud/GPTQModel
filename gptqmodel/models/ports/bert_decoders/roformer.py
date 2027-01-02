# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import Objective

from ..native.gpt2.modeling_gpt2 import GPT2SequenceSummary
from ..native.roberta.modeling_roberta import RobertaModelBase
from ..runtime import (
    GenericForQuestionAnswering,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output
from .configuration import RoFormerConfig
from .modeling import BertPredictionHead, _Backbone


class RoFormerModel(_Backbone):
    config_class = RoFormerConfig
    base_model_prefix = "roformer"

    def __init__(self, config):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional RoFormer requires an encoder without cross-attention")
        super().__init__(config)


class RoFormerModelBase(RobertaModelBase):
    config_class = RoFormerConfig
    base_model_prefix = "roformer"

    def __init__(self, config):
        super().__init__(config)
        self.roformer = RoFormerModel(config)

    def get_input_embeddings(self):
        return self.roformer.get_input_embeddings()


class RoFormerForMaskedLM(RoFormerModelBase):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "roformer.embeddings.token_embedding.weight",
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
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.roformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.cls.predictions(encoded.last_hidden_state)
        return MaskedLMOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RoFormerClassificationHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.activation = ACT2FN[config.hidden_act]
        self.out_proj = nn.Linear(config.hidden_size, config.labels)

    def forward(self, hidden_states):
        pooled = self.dense(self.dropout(hidden_states[:, 0]))
        return self.out_proj(self.dropout(self.activation(pooled)))


class RoFormerForSequenceClassification(RoFormerModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self.classifier = RoFormerClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.roformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(encoded.last_hidden_state)
        loss = self.loss_function(labels=labels, pooled_logits=logits, config=self.config) if labels is not None else None
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RoFormerForTokenClassification(RoFormerModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.roformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RoFormerForQuestionAnswering(GenericForQuestionAnswering, RobertaModelBase):
    objective = Objective.QUESTION_ANSWERING
    config_class = RoFormerConfig
    base_model_prefix = "roformer"
    base_model_class = RoFormerModel

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None,
                start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds, start_positions=start_positions, end_positions=end_positions, **kwargs,
        )


class RoFormerForMultipleChoice(RoFormerModelBase):
    def __init__(self, config):
        super().__init__(config)
        if config.summary_type not in {"first", "last", "mean", "cls_index"}:
            raise ValueError(f"Unsupported RoFormer summary type: {config.summary_type}")
        self.sequence_summary = GPT2SequenceSummary(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )
        encoded = self.roformer(**inputs, **kwargs)
        scores = self.classifier(self.sequence_summary(encoded.last_hidden_state))
        return multiple_choice_output(scores, choices, encoded, labels)
