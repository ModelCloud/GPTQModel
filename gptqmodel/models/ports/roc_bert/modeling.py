# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert_decoders.configuration import RoCBertConfig
from ..bert_decoders.pooled import PooledBertEncoder


class RoCBertModel(PooledBertEncoder):
    config_class = RoCBertConfig
    base_model_prefix = "roc_bert"
    # The RoCBert output ABI includes an empty tuple when diagnostics are requested.
    empty_cross_attentions = ()

    def forward(self, input_ids=None, input_shape_ids=None, input_pronunciation_ids=None,
                attention_mask=None, token_type_ids=None, position_ids=None, inputs_embeds=None, **kwargs):
        return super().forward(
            input_ids=input_ids, input_shape_ids=input_shape_ids, input_pronunciation_ids=input_pronunciation_ids,
            attention_mask=attention_mask, token_type_ids=token_type_ids, position_ids=position_ids,
            inputs_embeds=inputs_embeds, **kwargs,
        )
