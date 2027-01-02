# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert.checkpoint import checkpoint_key
from ..bert_decoders.configuration import RemBertConfig
from ..bert_decoders.modeling import _Backbone
from ..native.roberta.modeling_roberta import RobertaPooler
from ..runtime import BaseModelOutputWithPoolingAndCrossAttentions, can_return_tuple


class RemBertModel(_Backbone):
    config_class = RemBertConfig
    base_model_prefix = "rembert"

    def __init__(self, config, add_pooling_layer=True):
        if config.is_decoder or config.add_cross_attention:
            raise ValueError("RemBERT features require a bidirectional encoder without cross-attention")
        super().__init__(config)
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {checkpoint_key(name): value for name, value in state_dict.items()}

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, **kwargs):
        encoded = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
            position_ids=position_ids, inputs_embeds=inputs_embeds, **kwargs,
        )
        x = encoded.last_hidden_state
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=x, pooler_output=self.pooler(x) if self.pooler is not None else None,
            hidden_states=encoded.hidden_states, attentions=encoded.attentions,
        )
