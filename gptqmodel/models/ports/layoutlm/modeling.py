# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LayoutLM document representations from token IDs and OCR boxes."""

import torch
from torch import nn

from ..native.roberta.modeling_roberta import RobertaModel, RobertaModelBase
from ..runtime import (
    BaseModelOutputWithPoolingAndCrossAttentions,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from .configuration import LayoutLMConfig


class LayoutLMModel(RobertaModelBase):
    config_class = LayoutLMConfig
    base_model_prefix = "layoutlm"

    def __init__(self, config):
        super().__init__(config)
        self.layoutlm = RobertaModel(config)
        embed = self.layoutlm.embeddings
        for axis in ("x", "y", "h", "w"):
            embed.add_module(f"{axis}_position_embeddings", nn.Embedding(config.max_2d_position_embeddings, config.hidden_size))
        self.post_init()

    def get_input_embeddings(self):
        return self.layoutlm.embeddings.token_embedding

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids, bbox=None, attention_mask=None, token_type_ids=None, position_ids=None, **kwargs):
        if bbox is None:
            bbox = input_ids.new_zeros((*input_ids.shape, 4))
        if bbox.shape != (*input_ids.shape, 4) or bbox.dtype not in (torch.int32, torch.int64):
            raise ValueError("LayoutLM expects integer bbox coordinates [batch, tokens, 4]")
        if (bbox < 0).any() or (bbox >= self.config.max_2d_position_embeddings).any() or (bbox[..., :2] > bbox[..., 2:]).any():
            raise ValueError("LayoutLM bbox must contain ordered in-range left, top, right, bottom coordinates")
        left, top, right, bottom = bbox.unbind(-1)
        if position_ids is None:
            position_ids = torch.arange(input_ids.size(1), device=input_ids.device)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        embed = self.layoutlm.embeddings
        x = (
            embed.token_embedding(input_ids) + embed.position_embeddings(position_ids)
            + embed.x_position_embeddings(left) + embed.y_position_embeddings(top)
            + embed.x_position_embeddings(right) + embed.y_position_embeddings(bottom)
            + embed.h_position_embeddings(bottom - top) + embed.w_position_embeddings(right - left)
            + embed.token_type_embeddings(token_type_ids)
        )
        x = embed.dropout(embed.LayerNorm(x))
        mask = create_bidirectional_mask(self.config, x, attention_mask)
        states = self.layoutlm.encoder(x, attention_mask=mask).last_hidden_state
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=states, pooler_output=self.layoutlm.pooler(states)
        )
