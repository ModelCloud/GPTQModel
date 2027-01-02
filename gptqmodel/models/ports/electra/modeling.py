# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert_decoders.configuration import ElectraConfig
from ..bert_decoders.modeling import _Backbone
from ..runtime import can_return_tuple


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
