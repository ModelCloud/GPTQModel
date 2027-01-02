# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.bert_layers import BertPredictionTransform
from gptqmodel_torch.execution_traits import Objective

from ..bert.checkpoint import checkpoint_key
from ..native.roberta.configuration_roberta import RobertaConfig
from ..native.roberta.modeling_roberta import (
    RobertaEmbeddings,
    RobertaFFNOutput,
    RobertaIntermediate,
    RobertaLMHead,
    RobertaModelBase,
    RobertaOutput,
    RobertaPooler,
    RobertaSelfAttn,
)
from ..runtime import GradientCheckpointingLayer, ModelOutput, can_return_tuple
from ..runtime.loss import aligned_cross_entropy
from ..runtime.multiple_choice import flatten_choices


class LukeConfig(RobertaConfig):
    model_type = "luke"
    entity_vocab_size: int = 500000
    entity_emb_size: int = 256
    use_entity_aware_attention: bool = True
    type_vocab_size: int = 1
    max_position_embeddings: int = 514
    layer_norm_eps: float = 1e-5
    use_cache: bool = False


@dataclass
class LukeOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    pooler_output: torch.Tensor | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None
    entity_last_hidden_state: torch.Tensor | None = None
    entity_hidden_states: tuple | None = None


class LukeEntityEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.entity_embeddings = nn.Embedding(config.entity_vocab_size, config.entity_emb_size, padding_idx=0)
        self.entity_embedding_dense = (
            nn.Linear(config.entity_emb_size, width, bias=False) if config.entity_emb_size != width else nn.Identity()
        )
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, width)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, width)
        self.LayerNorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, ids, positions, types):
        if positions is None or positions.ndim != 3 or positions.shape[:2] != ids.shape:
            raise ValueError("LUKE needs entity_position_ids shaped [batch, entities, mentions]")
        vectors = self.entity_embedding_dense(self.entity_embeddings(ids))
        # Each entity uses the mean over its mention tokens, ignoring -1 padding.
        valid = positions.ne(-1).unsqueeze(-1)
        offsets = self.position_embeddings(positions.clamp_min(0))
        mean = (offsets * valid).sum(2) / valid.sum(2).clamp_min(1)
        segments = self.token_type_embeddings(torch.zeros_like(ids) if types is None else types)
        return self.dropout(self.LayerNorm(vectors + mean + segments))


class LukeSelfAttn(RobertaSelfAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx=layer_idx)
        if config.use_entity_aware_attention:
            self.w2e_query = nn.Linear(config.hidden_size, config.hidden_size)
            self.e2w_query = nn.Linear(config.hidden_size, config.hidden_size)
            self.e2e_query = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, states, mask, words):
        if words is None or words == states.size(1) or not self.config.use_entity_aware_attention:
            return super().forward(states, attention_mask=mask)

        def heads(tensor):
            return tensor.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

        # Keys and values are shared. The source and destination types select the query.
        keys = heads(self.k(states)).transpose(-1, -2)
        word_keys, entity_keys = keys[..., :words], keys[..., words:]

        def scores(x, to_word, to_entity):
            return torch.cat((heads(to_word(x)) @ word_keys, heads(to_entity(x)) @ entity_keys), dim=-1)

        top = scores(states[:, :words], self.q, self.w2e_query)
        bottom = scores(states[:, words:], self.e2w_query, self.e2e_query)
        logits = torch.cat((top, bottom), dim=-2) * self.scaling
        weights = self.dropout((logits + mask).softmax(dim=-1))
        context = weights @ heads(self.v(states))
        return context.transpose(1, 2).flatten(2), weights


class LukeLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.attention = nn.Module()
        self.attention.self = LukeSelfAttn(config, index)
        self.attention.output = RobertaOutput(config, config.hidden_size)
        self.intermediate = RobertaIntermediate(config)
        self.output = RobertaFFNOutput(config, config.intermediate_size)

    def forward(self, hidden_states, attention_mask=None, word_count=None, output_attentions=False, **kwargs):
        states, weights = self.attention.self(hidden_states, attention_mask, word_count)
        states = self.attention.output(states, hidden_states)
        states = self.output(self.intermediate(states), states)
        return (states, weights) if output_attentions else states


class LukeModel(RobertaModelBase):
    config_class = LukeConfig
    base_model_prefix = "luke"
    no_split_modules = ["LukeLayer"]
    _owns_checkpoint_key_normalization = True

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(k): v for k, v in state_dict.items()}

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        self.embeddings = RobertaEmbeddings(config)
        self.entity_embeddings = LukeEntityEmbeddings(config)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(LukeLayer(config, i) for i in range(config.layers_hidden))
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                entity_ids=None, entity_attention_mask=None, entity_token_type_ids=None, entity_position_ids=None,
                inputs_embeds=None, output_hidden_states=False, output_attentions=False, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids or inputs_embeds")
        states = self.embeddings(input_ids, token_type_ids, position_ids, inputs_embeds)
        words = states.size(1)
        if attention_mask is None:
            attention_mask = states.new_ones(states.shape[:2])
        if entity_ids is not None:
            entities = self.entity_embeddings(entity_ids, entity_position_ids, entity_token_type_ids)
            states = torch.cat((states, entities), dim=1)
            if entity_attention_mask is None:
                entity_attention_mask = torch.ones_like(entity_ids)
            attention_mask = torch.cat((attention_mask, entity_attention_mask), dim=1)
        mask = attention_mask[:, None, None, :].eq(0).to(states.dtype) * torch.finfo(states.dtype).min
        trace = [states] if output_hidden_states else []
        attentions = []
        for layer in self.encoder.layer:
            states = layer(states, attention_mask=mask, word_count=words, output_attentions=output_attentions)
            if output_attentions:
                states, weights = states
                attentions.append(weights)
            if output_hidden_states:
                trace.append(states)
        tokens = states[:, :words]
        return LukeOutput(
            last_hidden_state=tokens, pooler_output=self.pooler(tokens) if self.pooler is not None else None,
            hidden_states=tuple(x[:, :words] for x in trace) or None, attentions=tuple(attentions) or None,
            entity_last_hidden_state=states[:, words:] if entity_ids is not None else None,
            entity_hidden_states=tuple(x[:, words:] if entity_ids is not None else None for x in trace) or None,
        )


class LukeTaskModel(RobertaModelBase):
    config_class = LukeConfig
    base_model_prefix = "luke"
    no_split_modules = LukeModel.no_split_modules
    _owns_checkpoint_key_normalization = True
    _normalize_checkpoint_state_dict = staticmethod(LukeModel._normalize_checkpoint_state_dict)

    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        self.luke = LukeModel(config, add_pooling_layer=add_pooling_layer)

    def get_input_embeddings(self):
        return self.luke.get_input_embeddings()


@dataclass
class LukeMaskedOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    entity_logits: torch.Tensor | None = None
    hidden_states: tuple | None = None
    entity_hidden_states: tuple | None = None
    attentions: tuple | None = None


class LukeEntityPredictions(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.transform = BertPredictionTransform(
            config.hidden_size, config.entity_emb_size, config.layer_norm_eps, ACT2FN[config.hidden_act],
        )
        self.decoder = nn.Linear(config.entity_emb_size, config.entity_vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.entity_vocab_size))

    def forward(self, states):
        return self.decoder(self.transform(states)) + self.bias


class LukeForMaskedLM(LukeTaskModel):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {
        "lm_head.bias": "lm_head.decoder.bias",
        "entity_predictions.decoder.weight": "luke.entity_embeddings.entity_embeddings.weight",
    }

    def __init__(self, config):
        super().__init__(config)
        self.lm_head = RobertaLMHead(config)
        self.entity_predictions = LukeEntityPredictions(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                entity_ids=None, entity_attention_mask=None, entity_token_type_ids=None, entity_position_ids=None,
                inputs_embeds=None, labels=None, entity_labels=None, **kwargs):
        encoded = self.luke(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids,
            entity_ids=entity_ids, entity_attention_mask=entity_attention_mask, entity_token_type_ids=entity_token_type_ids,
            entity_position_ids=entity_position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.lm_head(encoded.last_hidden_state)
        loss = aligned_cross_entropy(logits, labels) if labels is not None else None
        entity_logits = self.entity_predictions(encoded.entity_last_hidden_state) if entity_ids is not None else None
        if entity_labels is not None:
            if entity_logits is None:
                raise ValueError("entity_labels require entity_ids")
            entity_loss = aligned_cross_entropy(entity_logits, entity_labels)
            loss = entity_loss if loss is None else loss + entity_loss
        return LukeMaskedOutput(
            loss=loss, logits=logits, entity_logits=entity_logits, hidden_states=encoded.hidden_states,
            entity_hidden_states=encoded.entity_hidden_states, attentions=encoded.attentions,
        )


@dataclass
class LukeClassifierOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    hidden_states: tuple | None = None
    entity_hidden_states: tuple | None = None
    attentions: tuple | None = None


class LukeClassifier(LukeTaskModel):
    output_size = None
    pool = True

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=self.pool)
        dropout = config.classifier_dropout
        self.dropout = nn.Dropout(config.hidden_dropout_prob if dropout is None else dropout)
        self.classifier = nn.Linear(config.hidden_size, self.output_size or config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                entity_ids=None, entity_attention_mask=None, entity_token_type_ids=None, entity_position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.luke(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids,
            entity_ids=entity_ids, entity_attention_mask=entity_attention_mask, entity_token_type_ids=entity_token_type_ids,
            entity_position_ids=entity_position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        states = encoded.pooler_output if self.pool else encoded.last_hidden_state
        logits = self.classifier(self.dropout(states))
        loss = None if labels is None else self._loss(logits, labels)
        return LukeClassifierOutput(
            entity_hidden_states=encoded.entity_hidden_states,
            loss=loss, logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class LukeForSequenceClassification(LukeClassifier):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def _loss(self, logits, labels):
        return self.loss_function(labels=labels, pooled_logits=logits, config=self.config)


class LukeForTokenClassification(LukeClassifier):
    objective = Objective.TOKEN_CLASSIFICATION
    pool = False
    _loss = staticmethod(aligned_cross_entropy)


@dataclass
class LukeQuestionAnsweringOutput(ModelOutput):
    loss: torch.Tensor | None = None
    start_logits: torch.Tensor | None = None
    end_logits: torch.Tensor | None = None
    hidden_states: tuple | None = None
    entity_hidden_states: tuple | None = None
    attentions: tuple | None = None


class LukeForQuestionAnswering(LukeTaskModel):
    objective = Objective.QUESTION_ANSWERING

    def __init__(self, config):
        super().__init__(config, add_pooling_layer=False)
        self.qa_outputs = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                entity_ids=None, entity_attention_mask=None, entity_token_type_ids=None, entity_position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        encoded = self.luke(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids,
            entity_ids=entity_ids, entity_attention_mask=entity_attention_mask, entity_token_type_ids=entity_token_type_ids,
            entity_position_ids=entity_position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        spans = self.qa_outputs(encoded.last_hidden_state)
        start, end = (scores.contiguous() for scores in spans.unbind(-1))
        return LukeQuestionAnsweringOutput(
            loss=self.loss_function(start, end, start_positions, end_positions, **kwargs),
            start_logits=start, end_logits=end, hidden_states=encoded.hidden_states,
            entity_hidden_states=encoded.entity_hidden_states, attentions=encoded.attentions,
        )


class LukeForMultipleChoice(LukeClassifier):
    output_size = 1

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                entity_ids=None, entity_attention_mask=None, entity_token_type_ids=None, entity_position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, token_type_ids, position_ids, inputs_embeds)
        if entity_ids is not None:
            tokens = input_ids if input_ids is not None else inputs_embeds
            if entity_ids.ndim != 3 or entity_ids.shape[:2] != tokens.shape[:2]:
                raise ValueError("entity_ids must match the batch and choice axes")
            inputs["entity_ids"] = entity_ids.flatten(0, 1)
            for name, tensor in (("entity_attention_mask", entity_attention_mask),
                                 ("entity_token_type_ids", entity_token_type_ids),
                                 ("entity_position_ids", entity_position_ids)):
                if tensor is not None:
                    if tensor.shape[:3] != entity_ids.shape:
                        raise ValueError(f"{name} must match entity_ids")
                    inputs[name] = tensor.flatten(0, 1)
        encoded = self.luke(**inputs, **kwargs)
        logits = self.classifier(self.dropout(encoded.pooler_output)).view(-1, choices)
        return LukeClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, entity_hidden_states=encoded.entity_hidden_states,
            attentions=encoded.attentions,
        )
