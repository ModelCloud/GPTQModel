# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from copy import copy
from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import Objective

from ..bert_decoders.configuration import BertConfig
from ..native.roberta.modeling_roberta import RobertaEmbeddings, RobertaLayer, RobertaModelBase
from ..runtime import (
    BaseModelOutputWithPooling,
    MaskedLMOutput,
    ModelOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices, multiple_choice_output
from .checkpoint import checkpoint_key


class AlbertConfig(BertConfig):
    model_type = "albert"
    vocab_size: int = 30000
    embedding_size: int = 128
    hidden_size: int = 4096
    intermediate_size: int = 16384
    num_attention_heads: int = 64
    num_hidden_groups: int = 1
    inner_group_num: int = 1
    hidden_act: str = "gelu_new"
    hidden_dropout_prob: float = 0.0
    attention_probs_dropout_prob: float = 0.0
    classifier_dropout_prob: float = 0.1
    bos_token_id: int = 2
    eos_token_id: int = 3
    use_cache: bool = False


class AlbertGroup(nn.Module):
    """One physical set of weights, invoked at several logical depths."""

    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(RobertaLayer(config, i) for i in range(config.inner_group_num))

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=attention_mask, **kwargs)
        return hidden_states


class AlbertEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding_hidden_mapping_in = nn.Linear(config.embedding_size, config.hidden_size)
        self.groups = nn.ModuleList(AlbertGroup(config) for _ in range(config.hidden_groups))
        self.depth = config.layers_hidden

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        x = self.embedding_hidden_mapping_in(hidden_states)
        for depth in range(self.depth):
            group = self.groups[depth * len(self.groups) // self.depth]
            x = group(x, attention_mask=attention_mask, **kwargs)
        return x


class AlbertModel(RobertaModelBase):
    config_class = AlbertConfig
    base_model_prefix = "albert"
    no_split_modules = ["AlbertGroup"]

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("ALBERT requires bidirectional self-attention")
        if not 1 <= config.hidden_groups <= config.layers_hidden or config.inner_group_num < 1:
            raise ValueError("ALBERT requires at least one layer per group and no more groups than logical layers")
        if config.hidden_size % config.attn_heads:
            raise ValueError("ALBERT hidden width must divide evenly across heads")
        embedding_config = copy(config)
        embedding_config.hidden_size = config.embedding_size
        self.embeddings = RobertaEmbeddings(embedding_config)
        self.embeddings.position_embeddings.padding_idx = None
        self.encoder = AlbertEncoder(config)
        self.pooler = nn.Linear(config.hidden_size, config.hidden_size) if add_pooling_layer else None
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(name): value for name, value in state_dict.items()}

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, output_attentions=None, output_hidden_states=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("ALBERT requires exactly one of input_ids and inputs_embeds")
        if position_ids is None:
            tokens = input_ids if input_ids is not None else inputs_embeds
            position_ids = self.embeddings.position_ids[:, :tokens.shape[1]]
        x = self.embeddings(input_ids, token_type_ids, position_ids, inputs_embeds)
        mask = create_bidirectional_mask(self.config, x, attention_mask)
        hidden = self.encoder(x, attention_mask=mask, **kwargs)
        pooled = self.pooler(hidden[:, 0]).tanh() if self.pooler is not None else None
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=pooled)


class AlbertTaskModel(RobertaModelBase):
    config_class = AlbertConfig
    base_model_prefix = "albert"
    no_split_modules = AlbertModel.no_split_modules
    _normalize_checkpoint_state_dict = staticmethod(AlbertModel._normalize_checkpoint_state_dict)

    def __init__(self, config, *, add_pooling_layer=False):
        super().__init__(config)
        self.albert = AlbertModel(config, add_pooling_layer=add_pooling_layer)

    def get_input_embeddings(self):
        return self.albert.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.albert.set_input_embeddings(value)


class AlbertPredictionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.embedding_size)
        self.activation = ACT2FN[config.hidden_act]
        self.LayerNorm = nn.LayerNorm(config.embedding_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.embedding_size, config.vocab)
        self.bias = self.decoder.bias

    def forward(self, hidden):
        return self.decoder(self.LayerNorm(self.activation(self.dense(hidden))))


class AlbertPredictionBase(AlbertTaskModel):
    _tied_weights_keys = {
        "predictions.decoder.weight": "albert.embeddings.token_embedding.weight",
        "predictions.bias": "predictions.decoder.bias",
    }

    def __init__(self, config, *, add_pooling_layer):
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        self.predictions = AlbertPredictionHead(config)

    def get_output_embeddings(self):
        return self.predictions.decoder



@dataclass
class AlbertForPreTrainingOutput(ModelOutput):
    loss: torch.Tensor | None = None
    prediction_logits: torch.Tensor | None = None
    sop_logits: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class AlbertForPreTraining(AlbertPredictionBase):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.sop_classifier = nn.Module()
        self.sop_classifier.dropout = nn.Dropout(config.classifier_dropout_prob)
        self.sop_classifier.classifier = nn.Linear(config.hidden_size, 2)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, sentence_order_label=None, **kwargs):
        encoded = self.albert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        predictions = self.predictions(encoded.last_hidden_state)
        order = self.sop_classifier.classifier(self.sop_classifier.dropout(encoded.pooler_output))
        loss = None
        if labels is not None and sentence_order_label is not None:
            loss = aligned_cross_entropy(predictions, labels) + aligned_cross_entropy(order, sentence_order_label)
        return AlbertForPreTrainingOutput(
            loss=loss, prediction_logits=predictions, sop_logits=order,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class AlbertForMaskedLM(AlbertPredictionBase):
    objective = Objective.MASKED_LM

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=False)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.albert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.predictions(encoded.last_hidden_state)
        return MaskedLMOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class AlbertClassificationBase(AlbertTaskModel):
    def __init__(self, config, *, add_pooling_layer):
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        dropout = config.classifier_dropout_prob
        self.dropout = nn.Dropout(config.hidden_dropout_prob if dropout is None else dropout)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.albert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        return self._classify(encoded, labels)


class AlbertForTokenClassification(AlbertClassificationBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=False)

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class AlbertForSequenceClassification(AlbertClassificationBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.pooler_output))
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class AlbertForQuestionAnswering(AlbertTaskModel):
    objective = Objective.QUESTION_ANSWERING
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=False)
        self.qa_outputs = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        encoded = self.albert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        spans = self.qa_outputs(encoded.last_hidden_state)
        start, end = (scores.contiguous() for scores in spans.unbind(-1))
        return QuestionAnsweringModelOutput(
            loss=self.loss_function(start, end, start_positions, end_positions, **kwargs),
            start_logits=start, end_logits=end, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class AlbertForMultipleChoice(AlbertTaskModel):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.dropout = nn.Dropout(config.classifier_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        encoded = self.albert(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        return multiple_choice_output(scores, choices, encoded, labels)
