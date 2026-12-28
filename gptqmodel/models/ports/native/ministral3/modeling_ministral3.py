# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ministral 3 uses the Mistral decoder with position-dependent query scaling."""

import torch

from ...residual_paths import lpcd_gqa
from ..mistral import modeling_mistral as mistral
from .configuration_ministral3 import Ministral3Config


def get_llama_4_attn_scale(positions_ids, beta, max_position_embeddings):
    segments = positions_ids // max_position_embeddings
    return (1 + beta * torch.log1p(segments.float()))[:, None, :, None]


class Ministral3Attention(mistral.MistralAttention):
    def scale_queries(self, queries, position_ids):
        parameters = self.config.rope_parameters
        beta = parameters.get("llama_4_scaling_beta")
        if beta is None:
            return queries
        factor = get_llama_4_attn_scale(position_ids, beta, parameters["original_max_position_embeddings"])
        return queries * factor.to(queries.dtype)

    @lpcd_gqa(window=lambda module: module.config.sliding_window)
    def forward(self, hidden_states, position_embeddings, attention_mask, position_ids, cache=None, **kwargs):
        return super().forward(hidden_states, position_embeddings, attention_mask,
                               cache=cache, position_ids=position_ids, **kwargs)


class Ministral3MLP(mistral.MistralMLP):
    pass


class Ministral3RMSNorm(mistral.MistralRMSNorm):
    pass


class Ministral3RotaryEmbedding(mistral.MistralRotaryEmbedding):
    pass


class Ministral3DecoderLayer(mistral.MistralDecoderLayer):
    attention_class = Ministral3Attention
    mlp_class = Ministral3MLP
    norm_class = Ministral3RMSNorm


class Ministral3ModelBase(mistral.MistralModelBase):
    config_class = Ministral3Config
    _no_split_modules = ["Ministral3DecoderLayer"]
    _can_record_outputs = {"hidden_states": Ministral3DecoderLayer, "attentions": Ministral3Attention}


class Ministral3Model(Ministral3ModelBase, mistral.MistralModel):
    layer_class = Ministral3DecoderLayer
    rotary_class = Ministral3RotaryEmbedding
    norm_class = Ministral3RMSNorm


class Ministral3ForCausalLM(Ministral3ModelBase, mistral.MistralForCausalLM):
    decoder_class = Ministral3Model


class Ministral3ForTokenClassification(Ministral3ModelBase, mistral.MistralForTokenClassification):
    decoder_class = Ministral3Model


class Ministral3ForSequenceClassification(Ministral3ModelBase, mistral.MistralForSequenceClassification):
    decoder_class = Ministral3Model


class Ministral3ForQuestionAnswering(Ministral3ModelBase, mistral.MistralForQuestionAnswering):
    decoder_class = Ministral3Model
