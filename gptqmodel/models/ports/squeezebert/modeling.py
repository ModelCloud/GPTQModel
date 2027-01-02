# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.bert_layers import RemBertPredictionHead
from gptqmodel_torch.execution_traits import Objective

from ..native.roberta.configuration_roberta import RobertaConfig
from ..native.roberta.modeling_roberta import (
    RobertaEmbeddings,
    RobertaEncoder,
    RobertaModel,
    RobertaModelBase,
    RobertaPooler,
)
from ..runtime import (
    MaskedLMOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
)
from ..runtime.loss import aligned_cross_entropy


class SqueezeBertConfig(RobertaConfig):
    model_type = "squeezebert"
    pad_token_id: int = 0
    use_cache: bool = False
    q_groups: int = 4
    k_groups: int = 4
    v_groups: int = 4
    intermediate_groups: int = 4
    output_groups: int = 4
    post_attention_groups: int = 1
    embedding_size: int = 768

    def validate_layout(self):
        groups = self.q_groups, self.k_groups, self.v_groups, self.intermediate_groups, self.output_groups
        if groups != (4,) * 5 or self.post_attention_groups != 1:
            raise ValueError("Expected four groups and one post-attention group")
        if self.embedding_size != self.hidden_size or self.hidden_size % 4 or self.intermediate_size % 4:
            raise ValueError("SqueezeBERT requires matching embedding and hidden widths and divisible channel counts")
        if self.is_decoder or self.add_cross_attention:
            raise ValueError("SqueezeBERT is an encoder")


class GroupedLinear(nn.ModuleList):
    """One packable matrix per independent group in a pointwise convolution."""

    def __init__(self, inputs, outputs):
        super().__init__(nn.Linear(inputs // 4, outputs // 4) for _ in range(4))

    def forward(self, x):
        return torch.cat([layer(part) for layer, part in zip(self, x.chunk(4, dim=-1), strict=True)], dim=-1)


class SqueezeBertEmbeddings(RobertaEmbeddings):
    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None, cache_length=0):
        if position_ids is None:
            source = input_ids if input_ids is not None else inputs_embeds
            position_ids = torch.arange(source.size(1), device=source.device).unsqueeze(0)
        return super().forward(input_ids, token_type_ids, position_ids, inputs_embeds)


class SqueezeBertModel(RobertaModel):
    config_class = SqueezeBertConfig
    base_model_prefix = "transformer"

    def __init__(self, config, add_pooling_layer=True):
        config.validate_layout()
        RobertaModelBase.__init__(self, config)
        self.embeddings = SqueezeBertEmbeddings(config)
        self.embeddings.position_embeddings.padding_idx = None
        self.encoder = RobertaEncoder(config)
        width = config.hidden_size
        for layer in self.encoder.layer:
            for name in ("q", "k", "v"):
                setattr(layer.attention.self, name, GroupedLinear(width, width))
            layer.intermediate.up = GroupedLinear(width, config.intermediate_size)
            layer.output.down = GroupedLinear(config.intermediate_size, width)
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()


class SqueezeBertForMaskedLM(RobertaModelBase):
    config_class = SqueezeBertConfig
    base_model_prefix = "transformer"
    objective = Objective.MASKED_LM
    _tied_weights_keys = {"lm_head.decoder.weight": "transformer.embeddings.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.transformer = SqueezeBertModel(config)
        self.lm_head = RemBertPredictionHead(
            config.hidden_size, config.hidden_size, config.layer_norm_eps, ACT2FN[config.hidden_act], config.vocab,
        )
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.transformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.lm_head(encoded.last_hidden_state)
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class SqueezeBertClassifier(RobertaModelBase):
    config_class = SqueezeBertConfig
    base_model_prefix = "transformer"

    def __init__(self, config):
        super().__init__(config)
        self.transformer = SqueezeBertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.transformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        return self._classify(encoded, labels)


class SqueezeBertForSequenceClassification(SqueezeBertClassifier):
    objective = Objective.SEQUENCE_CLASSIFICATION

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.pooler_output))
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(
            logits=logits, loss=loss, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class SqueezeBertForTokenClassification(SqueezeBertClassifier):
    objective = Objective.TOKEN_CLASSIFICATION

    def _classify(self, encoded, labels):
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class SqueezeBertForQuestionAnswering(RobertaModelBase):
    config_class = SqueezeBertConfig
    base_model_prefix = "transformer"
    objective = Objective.QUESTION_ANSWERING

    def __init__(self, config):
        super().__init__(config)
        if config.labels != 2:
            raise ValueError("SqueezeBERT span prediction requires two output scores")
        self.transformer = SqueezeBertModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        encoded = self.transformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        spans = self.qa_outputs(encoded.last_hidden_state)
        start, end = (scores.contiguous() for scores in spans.unbind(-1))
        return QuestionAnsweringModelOutput(
            loss=self.loss_function(start, end, start_positions, end_positions, **kwargs),
            start_logits=start, end_logits=end, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
