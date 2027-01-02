# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.execution_traits import Objective

from ..native.auto import NativeModelBase
from ..native.bart.modeling_bart import BartClassificationHead
from ..runtime import SequenceClassifierOutput, can_return_tuple
from . import ReformerConfig, ReformerModel


class ReformerForSequenceClassification(NativeModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = ReformerConfig
    base_model_prefix = "reformer"
    no_split_modules = ReformerModel.no_split_modules

    def __init__(self, config):
        super().__init__(config)
        self.reformer = ReformerModel(config)
        dropout = config.classifier_dropout
        self.classifier = BartClassificationHead(
            2 * config.hidden_size, config.hidden_size, config.labels,
            config.hidden_dropout_prob if dropout is None else dropout,
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.reformer.get_input_embeddings()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
                num_hashes=None, labels=None, **kwargs):
        encoded = self.reformer(
            input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds,
            num_hashes=num_hashes, use_cache=False,
        )
        logits = self.classifier(encoded.last_hidden_state[:, 0])
        loss = None if labels is None else self.loss_function(labels=labels, pooled_logits=logits, config=self.config)
        return SequenceClassifierOutput(logits=logits, loss=loss)
