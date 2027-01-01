# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn

from ..native.roberta.modeling_roberta import RobertaAttn, RobertaLayer, RobertaModel, RobertaModelBase
from ..runtime import ModelOutput
from .configuration import LxmertConfig


@dataclass
class AnswerOutput(ModelOutput):
    question_answering_score: torch.Tensor | None = None


class RegionProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.visn_fc = nn.Linear(config.visual_feat_dim, width)
        self.box_fc = nn.Linear(config.visual_pos_dim, width)
        self.visn_layer_norm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.box_layer_norm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def forward(self, features, boxes):
        return (self.visn_layer_norm(self.visn_fc(features)) + self.box_layer_norm(self.box_fc(boxes))) * 0.5


class CrossLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.exchange = RobertaAttn(config, is_cross_attention=True)
        self.language = RobertaLayer(config, index)
        self.vision = RobertaLayer(config, index)

    def forward(self, text, regions, text_mask, region_mask):
        # The same attention weights read each original stream before either is updated.
        question = self.exchange(text, encoder_hidden_states=regions, encoder_attention_mask=region_mask)
        objects = self.exchange(regions, encoder_hidden_states=text, encoder_attention_mask=text_mask)
        return self.language(question, attention_mask=text_mask), self.vision(objects, attention_mask=region_mask)


def _bias(mask, states):
    if mask is None:
        return None
    return states.new_zeros(mask.shape).masked_fill(~mask.bool(), torch.finfo(states.dtype).min)[:, None, None, :]


@dataclass
class LxmertOutput(ModelOutput):
    language_output: torch.Tensor | None = None
    vision_output: torch.Tensor | None = None
    pooled_output: torch.Tensor | None = None


class LxmertModel(RobertaModel):
    config_class = LxmertConfig
    base_model_prefix = ""

    def __init__(self, config):
        super().__init__(config)
        self.encoder.visn_fc = RegionProjection(config)
        self.encoder.r_layers = nn.ModuleList(RobertaLayer(config, i) for i in range(config.r_layers))
        self.encoder.x_layers = nn.ModuleList(CrossLayer(config, i) for i in range(config.x_layers))
        self.post_init()

    def forward(self, input_ids, visual_feats, visual_pos, attention_mask=None, visual_attention_mask=None,
                token_type_ids=None, **kwargs):
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        text = self.embeddings(input_ids, token_type_ids=token_type_ids, position_ids=positions)
        encoder = self.encoder
        text_mask = _bias(attention_mask, text)
        text = encoder(text, attention_mask=text_mask).last_hidden_state
        regions = encoder.visn_fc(visual_feats.to(text.dtype), visual_pos.to(text.dtype))
        region_mask = _bias(visual_attention_mask, regions)
        for layer in encoder.r_layers:
            regions = layer(regions, attention_mask=region_mask)
        for layer in encoder.x_layers:
            text, regions = layer(text, regions, text_mask, region_mask)
        return LxmertOutput(language_output=text, vision_output=regions, pooled_output=self.pooler(text))


class LxmertForQuestionAnswering(RobertaModelBase):
    config_class = LxmertConfig
    base_model_prefix = "lxmert"

    def __init__(self, config):
        super().__init__(config)
        self.lxmert = LxmertModel(config)
        width = config.hidden_size
        self.answer_head = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.LayerNorm(2 * width, eps=config.layer_norm_eps),
            nn.Linear(2 * width, config.num_qa_labels),
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.lxmert.embeddings.token_embedding

    def forward(self, input_ids, visual_feats, visual_pos, attention_mask=None, visual_attention_mask=None,
                token_type_ids=None, **kwargs):
        features = self.lxmert(input_ids, visual_feats, visual_pos, attention_mask, visual_attention_mask, token_type_ids)
        return AnswerOutput(question_answering_score=self.answer_head(features.pooled_output))
