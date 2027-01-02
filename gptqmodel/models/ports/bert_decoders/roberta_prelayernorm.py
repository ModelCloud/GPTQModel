# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..native.roberta.modeling_roberta import RobertaClassificationHead, RobertaLMHead, RobertaModelBase, RobertaPooler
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
from .configuration import RobertaPreLayerNormConfig, XLMRobertaXLConfig
from .modeling import _Backbone


class RobertaPreLayerNormModel(_Backbone):
    config_class = RobertaPreLayerNormConfig
    base_model_prefix = "roberta_prelayernorm"

    def __init__(self, config, add_pooling_layer=True):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional pre-norm RoBERTa requires an encoder without cross-attention")
        super().__init__(config)
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        encoded = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        hidden = encoded.last_hidden_state
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=hidden, pooler_output=self.pooler(hidden) if self.pooler is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions, cross_attentions=encoded.cross_attentions,
        )


class XLMRobertaXLModel(RobertaPreLayerNormModel):
    """The XL configuration selects the encoder-owned final norm and unnormalized embeddings."""

    config_class = XLMRobertaXLConfig
    base_model_prefix = "roberta"


class RobertaPreLayerNormModelBase(RobertaModelBase):
    backbone_class = RobertaPreLayerNormModel
    config_class = RobertaPreLayerNormConfig
    base_model_prefix = "roberta_prelayernorm"

    def __init__(self, config, *, add_pooling_layer=False):
        super().__init__(config)
        setattr(self, self.base_model_prefix, self.backbone_class(config, add_pooling_layer=add_pooling_layer))


class RobertaPreLayerNormForMaskedLM(RobertaPreLayerNormModelBase):
    objective = Objective.MASKED_LM
    _tied_weights_keys = {
        "lm_head.decoder.weight": "roberta_prelayernorm.embeddings.token_embedding.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(self, config):
        super().__init__(config)
        self.lm_head = RobertaLMHead(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, value):
        self.lm_head.decoder = value
        self.lm_head.bias = value.bias

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.lm_head(encoded.last_hidden_state)
        return MaskedLMOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RobertaPreLayerNormForSequenceClassification(RobertaPreLayerNormModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self.classifier = RobertaClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(encoded.last_hidden_state)
        loss = self.loss_function(labels=labels, pooled_logits=logits, config=self.config) if labels is not None else None
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RobertaPreLayerNormForTokenClassification(RobertaPreLayerNormModelBase):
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
        encoded = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class RobertaPreLayerNormForQuestionAnswering(GenericForQuestionAnswering, RobertaModelBase):
    objective = Objective.QUESTION_ANSWERING
    config_class = RobertaPreLayerNormConfig
    base_model_prefix = "roberta_prelayernorm"

    def _build_base_model(self, config):
        return RobertaPreLayerNormModel(config, add_pooling_layer=False)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, start_positions=None, end_positions=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds,
            start_positions=start_positions, end_positions=end_positions, **kwargs,
        )


class RobertaPreLayerNormForMultipleChoice(RobertaPreLayerNormModelBase):
    def __init__(self, config):
        super().__init__(config, add_pooling_layer=True)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        choices, inputs = flatten_choices(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds,
        )
        encoded = self.base_model(**inputs, **kwargs)
        scores = self.classifier(self.dropout(encoded.pooler_output))
        return multiple_choice_output(scores, choices, encoded, labels)


class XLMRobertaXLForMaskedLM(RobertaPreLayerNormForMaskedLM):
    objective = Objective.MASKED_LM
    config_class = XLMRobertaXLConfig
    backbone_class = XLMRobertaXLModel
    base_model_prefix = "roberta"
    _tied_weights_keys = {
        "lm_head.decoder.weight": "roberta.embeddings.token_embedding.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }


class XLMRobertaXLForSequenceClassification(RobertaPreLayerNormForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = XLMRobertaXLConfig
    backbone_class = XLMRobertaXLModel
    base_model_prefix = "roberta"


class XLMRobertaXLForTokenClassification(RobertaPreLayerNormForTokenClassification):
    objective = Objective.TOKEN_CLASSIFICATION
    config_class = XLMRobertaXLConfig
    backbone_class = XLMRobertaXLModel
    base_model_prefix = "roberta"


class XLMRobertaXLForQuestionAnswering(RobertaPreLayerNormForQuestionAnswering):
    objective = Objective.QUESTION_ANSWERING
    config_class = XLMRobertaXLConfig
    base_model_prefix = "roberta"

    def _build_base_model(self, config):
        if config.labels != 2:
            raise ValueError("XLM-RoBERTa XL requires two span labels")
        return XLMRobertaXLModel(config, add_pooling_layer=False)


class XLMRobertaXLForMultipleChoice(RobertaPreLayerNormForMultipleChoice):
    config_class = XLMRobertaXLConfig
    backbone_class = XLMRobertaXLModel
    base_model_prefix = "roberta"
