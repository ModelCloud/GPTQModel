# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from ..bert_decoders.configuration import BertConfig
from ..native.roberta.modeling_roberta import RobertaModel, RobertaModelBase
from ..runtime import SequenceClassifierOutput, can_return_tuple
from ..runtime.loss import aligned_cross_entropy


class BertModel(RobertaModel):
    config_class = BertConfig
    base_model_prefix = "bert"

    def __init__(self, config, add_pooling_layer=True):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional BERT requires an encoder without cross-attention")
        super().__init__(config, add_pooling_layer=add_pooling_layer)
        self.embeddings.position_embeddings.padding_idx = None

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        # BERT counts positions from zero, including padding, independently of token IDs.
        if position_ids is None:
            tokens = input_ids if input_ids is not None else inputs_embeds
            if tokens is None:
                raise ValueError("BERT requires input_ids or inputs_embeds")
            position_ids = self.embeddings.position_ids[:, :tokens.shape[1]]
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )


class BertModelBase(RobertaModelBase):
    config_class = BertConfig
    base_model_prefix = "bert"

    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config)

    def get_input_embeddings(self):
        return self.bert.get_input_embeddings()


class BertForNextSentencePrediction(BertModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.cls = nn.Module()
        self.cls.seq_relationship = nn.Linear(config.hidden_size, 2)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.bert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.cls.seq_relationship(encoded.pooler_output)
        return SequenceClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
