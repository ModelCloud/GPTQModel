# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.bert_layers import BertPredictionTransform

from ..bert_decoders.configuration import ElectraConfig
from ..bert_decoders.modeling import _Backbone
from ..native.roberta.modeling_roberta import RobertaModelBase
from ..runtime import MaskedLMOutput, can_return_tuple
from ..runtime.loss import aligned_cross_entropy


class ElectraModel(_Backbone):
    config_class = ElectraConfig
    base_model_prefix = "electra"

    def __init__(self, config):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional ELECTRA requires an encoder without cross-attention")
        super().__init__(config)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        return super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )


class ElectraForMaskedLM(RobertaModelBase):
    config_class = ElectraConfig
    base_model_prefix = "electra"
    _tied_weights_keys = {"generator_lm_head.weight": "electra.embeddings.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.electra = ElectraModel(config)
        self.generator_predictions = BertPredictionTransform(
            config.hidden_size, config.embedding_size, config.layer_norm_eps, ACT2FN["gelu"]
        )
        self.generator_lm_head = nn.Linear(config.embedding_size, config.vocab)
        self.post_init()

    def get_input_embeddings(self):
        return self.electra.get_input_embeddings()

    def get_output_embeddings(self):
        return self.generator_lm_head

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, **kwargs):
        encoded = self.electra(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.generator_lm_head(self.generator_predictions(encoded.last_hidden_state))
        return MaskedLMOutput(
            logits=logits, loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
