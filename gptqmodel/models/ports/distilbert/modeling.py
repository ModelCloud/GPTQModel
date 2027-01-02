# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import Objective

from ..configuration import ModelingConfig
from ..native.roberta.modeling_roberta import RobertaEncoder, RobertaModelBase
from ..runtime import (
    BaseModelOutput,
    MaskedLMOutput,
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


class DistilBertConfig(ModelingConfig):
    model_type = "distilbert"
    attribute_map = {
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "hidden_size": "dim",
        "intermediate_size": "hidden_dim",
        "hidden_act": "activation",
        "hidden_dropout_prob": "dropout",
        "attention_probs_dropout_prob": "attention_dropout",
    }
    vocab_size: int = 30522
    tie_word_embeddings: bool = True
    dim: int = 768
    hidden_dim: int = 3072
    n_layers: int = 6
    n_heads: int = 12
    activation: str = "gelu"
    dropout: float = 0.1
    seq_classif_dropout: float = 0.2
    qa_dropout: float = 0.1
    attention_dropout: float = 0.1
    max_position_embeddings: int = 512
    sinusoidal_pos_embds: bool = False
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    pad_token_id: int = 0
    is_decoder: bool = False
    add_cross_attention: bool = False


class DistilBertEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, inputs_embeds):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("DistilBERT requires exactly one of input_ids and inputs_embeds")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        positions = torch.arange(x.size(1), device=x.device)
        return self.dropout(self.LayerNorm(x + self.position_embeddings(positions)))


class DistilBertModel(RobertaModelBase):
    config_class = DistilBertConfig
    base_model_prefix = "distilbert"

    def __init__(self, config):
        super().__init__(config)
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("DistilBERT requires a bidirectional encoder without cross-attention")
        if config.hidden_size % config.attn_heads:
            raise ValueError("DistilBERT width must be divisible by the number of heads")
        self.embeddings = DistilBertEmbeddings(config)
        self.transformer = RobertaEncoder(config)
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
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, output_attentions=None,
                output_hidden_states=None, **kwargs):
        x = self.embeddings(input_ids, inputs_embeds)
        mask = create_bidirectional_mask(self.config, x, attention_mask)
        encoded = self.transformer(x, attention_mask=mask, **kwargs)
        return BaseModelOutput(last_hidden_state=encoded.last_hidden_state)


class DistilBertTaskModel(RobertaModelBase):
    config_class = DistilBertConfig
    base_model_prefix = "distilbert"

    def __init__(self, config):
        super().__init__(config)
        self.distilbert = DistilBertModel(config)

    def get_input_embeddings(self):
        return self.distilbert.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.distilbert.set_input_embeddings(value)


class DistilBertForMaskedLM(DistilBertTaskModel):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {"vocab_projector.weight": "distilbert.embeddings.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.vocab_transform = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = ACT2FN[config.hidden_act]
        self.vocab_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.vocab_projector = nn.Linear(config.hidden_size, config.vocab)
        self.post_init()

    def get_output_embeddings(self):
        return self.vocab_projector

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.distilbert(
            input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs,
        )
        x = self.activation(self.vocab_transform(encoded.last_hidden_state))
        logits = self.vocab_projector(self.vocab_layer_norm(x))
        return MaskedLMOutput(
            logits=logits, loss=None if labels is None else aligned_cross_entropy(logits, labels),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class DistilBertPooledClassifier(DistilBertTaskModel):
    def __init__(self, config, outputs):
        super().__init__(config)
        self.pre_classifier = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.seq_classif_dropout)
        self.classifier = nn.Linear(config.hidden_size, outputs)
        self.post_init()

    def classify(self, encoded):
        pooled = self.pre_classifier(encoded.last_hidden_state[:, 0]).relu()
        return self.classifier(self.dropout(pooled))


class DistilBertForMultipleChoice(DistilBertPooledClassifier):
    def __init__(self, config):
        super().__init__(config, 1)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(input_ids, attention_mask, inputs_embeds=inputs_embeds)
        encoded = self.distilbert(**inputs, **kwargs)
        return multiple_choice_output(self.classify(encoded), choices, encoded, labels)


class DistilBertForSequenceClassification(DistilBertPooledClassifier):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config, config.labels)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.distilbert(
            input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classify(encoded)
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            logits=logits, loss=loss, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class DistilBertForTokenClassification(DistilBertTaskModel):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.distilbert(
            input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, loss=None if labels is None else aligned_cross_entropy(logits, labels),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class DistilBertForQuestionAnswering(DistilBertTaskModel):
    objective = Objective.QUESTION_ANSWERING
    def __init__(self, config):
        super().__init__(config)
        if config.labels != 2:
            raise ValueError("DistilBERT question answering requires two span scores per token")
        self.dropout = nn.Dropout(config.qa_dropout)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, start_positions=None,
                end_positions=None, **kwargs):
        encoded = self.distilbert(
            input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs,
        )
        scores = self.qa_outputs(self.dropout(encoded.last_hidden_state))
        start_logits, end_logits = scores.unbind(-1)
        loss = self.loss_function(start_logits, end_logits, start_positions, end_positions)
        return QuestionAnsweringModelOutput(
            loss=loss, start_logits=start_logits.contiguous(), end_logits=end_logits.contiguous(),
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
