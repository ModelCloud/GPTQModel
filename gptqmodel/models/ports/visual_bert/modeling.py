# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from ..native.roberta.modeling_roberta import RobertaModel, RobertaModelBase, SequenceClassifierOutput
from .configuration import VisualBertConfig


class _VisualBertClassifier(RobertaModelBase):
    config_class = VisualBertConfig
    base_model_prefix = "visual_bert"

    def __init__(self, config):
        super().__init__(config)
        self.visual_bert = RobertaModel(config)
        embed = self.visual_bert.embeddings
        embed.visual_projection = nn.Linear(config.visual_embedding_dim, config.hidden_size)
        embed.visual_position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        embed.visual_token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.cls = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def get_input_embeddings(self):
        return self.visual_bert.embeddings.token_embedding

    def forward(self, input_ids, visual_embeds, attention_mask=None, visual_attention_mask=None,
                token_type_ids=None, visual_token_type_ids=None, image_text_alignment=None, **kwargs):
        if image_text_alignment is not None:
            raise ValueError("VisualBERT supports unaligned region features")
        embed = self.visual_bert.embeddings
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        if visual_attention_mask is None:
            visual_attention_mask = input_ids.new_ones(visual_embeds.shape[:2])
        if visual_token_type_ids is None:
            visual_token_type_ids = input_ids.new_ones(visual_embeds.shape[:2])
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        text = embed.token_embedding(input_ids) + embed.token_type_embeddings(token_type_ids)
        regions = embed.visual_projection(visual_embeds.to(text.dtype))
        regions = regions + embed.visual_token_type_embeddings(visual_token_type_ids)
        joint = torch.cat((text + embed.position_embeddings(positions),
                           regions + embed.visual_position_embeddings.weight[0]), dim=1)
        mask = torch.cat((attention_mask, visual_attention_mask), dim=1)
        bias = joint.new_zeros(mask.shape).masked_fill(~mask.bool(), torch.finfo(joint.dtype).min)
        states = self.visual_bert.encoder(embed.LayerNorm(joint), attention_mask=bias[:, None, None, :])
        selected = self._select(states.last_hidden_state, attention_mask)
        return SequenceClassifierOutput(logits=self.cls(selected))


class VisualBertForQuestionAnswering(_VisualBertClassifier):
    def _select(self, hidden_states, attention_mask):
        # VQA reads the question mark immediately before the final separator.
        index = attention_mask.long().sum(-1) - 2
        if (index < 0).any() or (attention_mask[:, 1:] > attention_mask[:, :-1]).any():
            raise ValueError("VisualBERT needs at least two question tokens with right padding")
        return hidden_states[torch.arange(index.size(0), device=index.device), index]


class VisualBertForVisualReasoning(_VisualBertClassifier):
    def _select(self, hidden_states, attention_mask):
        return self.visual_bert.pooler(hidden_states)
