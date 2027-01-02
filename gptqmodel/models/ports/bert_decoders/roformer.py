# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from torch import nn

from ..native.roberta.modeling_roberta import RobertaModelBase
from ..runtime import MaskedLMOutput, can_return_tuple
from ..runtime.loss import aligned_cross_entropy
from .configuration import RoFormerConfig
from .modeling import BertPredictionHead, _Backbone


class RoFormerModel(_Backbone):
    config_class = RoFormerConfig
    base_model_prefix = "roformer"

    def __init__(self, config):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("Bidirectional RoFormer requires an encoder without cross-attention")
        super().__init__(config)


class RoFormerForMaskedLM(RobertaModelBase):
    config_class = RoFormerConfig
    base_model_prefix = "roformer"
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "roformer.embeddings.token_embedding.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }

    def __init__(self, config):
        super().__init__(config)
        self.roformer = RoFormerModel(config)
        self.cls = nn.Module()
        self.cls.predictions = BertPredictionHead(config, with_transform=True)
        self.post_init()

    def get_input_embeddings(self):
        return self.roformer.get_input_embeddings()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None, labels=None, **kwargs):
        encoded = self.roformer(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
        logits = self.cls.predictions(encoded.last_hidden_state)
        return MaskedLMOutput(
            loss=aligned_cross_entropy(logits, labels) if labels is not None else None,
            logits=logits, hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
