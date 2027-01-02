# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.execution_traits import Objective

from ..bert.modeling import (
    BertForMaskedLM,
    BertForMultipleChoice,
    BertForQuestionAnswering,
    BertForSequenceClassification,
    BertForTokenClassification,
)
from ..bert_decoders.configuration import MegatronBertConfig
from ..bert_decoders.modeling import _Backbone
from ..native.roberta.modeling_roberta import RobertaPooler
from ..runtime import (
    BaseModelOutputWithPoolingAndCrossAttentions,
    can_return_tuple,
)


class MegatronBertModel(_Backbone):
    config_class = MegatronBertConfig
    base_model_prefix = "bert"

    def __init__(self, config, add_pooling_layer=True):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional Megatron-BERT requires an encoder without cross-attention")
        super().__init__(config)
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                position_ids=None, inputs_embeds=None, **kwargs):
        encoded = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        hidden = encoded.last_hidden_state
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=hidden, pooler_output=self.pooler(hidden) if self.pooler is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )


class MegatronBertForMaskedLM(BertForMaskedLM):
    objective = Objective.MASKED_LM
    config_class = MegatronBertConfig
    backbone_class = MegatronBertModel


class _MegatronBertClassifierMixin:
    config_class = MegatronBertConfig
    backbone_class = MegatronBertModel

    def __init__(self, config):
        super().__init__(config)
        # Megatron-BERT uses the hidden dropout rate even with a classifier override.
        self.dropout.p = config.hidden_dropout_prob


class MegatronBertForSequenceClassification(_MegatronBertClassifierMixin, BertForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    pass


class MegatronBertForTokenClassification(_MegatronBertClassifierMixin, BertForTokenClassification):
    objective = Objective.TOKEN_CLASSIFICATION
    pass


class MegatronBertForQuestionAnswering(BertForQuestionAnswering):
    objective = Objective.QUESTION_ANSWERING
    config_class = MegatronBertConfig
    backbone_class = MegatronBertModel

    def __init__(self, config):
        if config.num_labels != 2:
            raise ValueError("Megatron-BERT question answering requires two labels for start and end positions")
        super().__init__(config)


class MegatronBertForMultipleChoice(_MegatronBertClassifierMixin, BertForMultipleChoice):
    pass
