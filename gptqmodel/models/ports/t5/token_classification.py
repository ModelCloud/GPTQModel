# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..runtime import TokenClassifierOutput, can_return_tuple
from ..runtime.loss import aligned_cross_entropy
from .modeling import T5EncoderBase


class T5ForTokenClassification(T5EncoderBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs)
        logits = self.classifier(self.dropout(encoded.last_hidden_state))
        return TokenClassifierOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
