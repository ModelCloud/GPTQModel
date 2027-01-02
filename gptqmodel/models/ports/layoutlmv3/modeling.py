# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import nn

from gptqmodel_torch.execution_traits import Objective

from ..native.roberta.modeling_roberta import (
    RobertaClassificationHead,
    RobertaEmbeddings,
    RobertaEncoder,
    RobertaModelBase,
)
from ..runtime import QuestionAnsweringModelOutput, SequenceClassifierOutput, TokenClassifierOutput
from .configuration import LayoutLMv3Config


def _bias(values, projection, maximum):
    distance = values[:, None, :] - values[:, :, None]
    half = projection.in_features // 2
    exact = half // 2
    span = distance.abs()
    log = (span.float().clamp_min(exact) / exact).log() / math.log(maximum / exact)
    bucket = torch.where(span < exact, span, exact + (exact * log).long())
    index = (distance > 0).long() * half + bucket.clamp_max(half - 1)
    return projection.weight.T[index].permute(0, 3, 1, 2)


class LayoutLMv3Model(RobertaModelBase):
    config_class = LayoutLMv3Config
    base_model_prefix = "layoutlmv3"

    def __init__(self, config):
        super().__init__(config)
        m = self.layoutlmv3 = nn.Module()
        d = config.hidden_size
        m.embeddings = RobertaEmbeddings(config)
        for name in "xyhw":
            size = config.coordinate_size if name in "xy" else config.shape_size
            setattr(m.embeddings, name + "_position_embeddings", nn.Embedding(config.max_2d_position_embeddings, size))
        m.patch_embed = nn.Module()
        patch = config.patch_size
        m.patch_embed.proj = nn.Conv2d(3, d, patch, stride=patch)
        m.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        m.pos_embed = nn.Parameter(torch.zeros(1, (config.input_size // patch)**2 + 1, d))
        m.norm = nn.LayerNorm(d, eps=1e-6)
        m.LayerNorm = nn.LayerNorm(d, eps=config.layer_norm_eps)
        m.encoder = RobertaEncoder(config)
        m.encoder.rel_pos_bias = nn.Linear(config.rel_pos_bins, config.attn_heads, bias=False)
        m.encoder.rel_pos_x_bias = nn.Linear(config.rel_2d_pos_bins, config.attn_heads, bias=False)
        m.encoder.rel_pos_y_bias = nn.Linear(config.rel_2d_pos_bins, config.attn_heads, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.layoutlmv3.embeddings.token_embedding

    def _text(self, ids, boxes, types):
        e = self.layoutlmv3.embeddings
        x, y, right, bottom = boxes.unbind(-1)
        spatial = torch.cat((
            e.x_position_embeddings(x), e.y_position_embeddings(y),
            e.x_position_embeddings(right), e.y_position_embeddings(bottom),
            e.h_position_embeddings((bottom - y).clamp_min(0)),
            e.w_position_embeddings((right - x).clamp_min(0)),
        ), dim=-1)
        active = ids.ne(self.config.pad_token_id).long()
        pos = active.cumsum(1) * active + self.config.pad_token_id
        text = e.token_embedding(ids) + e.token_type_embeddings(types)
        return e.LayerNorm(text + e.position_embeddings(pos) + spatial)

    def forward(self, input_ids=None, bbox=None, pixel_values=None, attention_mask=None, token_type_ids=None, **kwargs):
        c = self.config
        m = self.layoutlmv3
        states, masks, boxes, positions = [], [], [], []
        if input_ids is not None:
            if bbox is None:
                bbox = input_ids.new_zeros((*input_ids.shape, 4))
            if token_type_ids is None:
                token_type_ids = torch.zeros_like(input_ids)
            states.append(self._text(input_ids, bbox, token_type_ids))
            boxes.append(bbox)
            masks.append(torch.ones_like(input_ids) if attention_mask is None else attention_mask)
            positions.append(torch.arange(input_ids.size(1), device=input_ids.device))
        if pixel_values is not None:
            if pixel_values.shape[-2:] != (c.input_size, c.input_size):
                raise ValueError("Expected configured square page resolution")
            grid = m.patch_embed.proj(pixel_values.to(m.cls_token.dtype))
            batch, _, side, _ = grid.shape
            visual = torch.cat((m.cls_token.expand(batch, -1, -1), grid.flatten(2).transpose(1, 2)), 1)
            states.append(m.norm(visual + m.pos_embed))
            # Patch boxes use normalized page coordinates. Visual CLS spans the page.
            edges = torch.arange(side + 1, device=grid.device) * 1000 // side
            y, x = torch.meshgrid(edges[:-1], edges[:-1], indexing="ij")
            b, r = torch.meshgrid(edges[1:], edges[1:], indexing="ij")
            coords = torch.stack((x, y, r, b), dim=-1).reshape(-1, 4)
            page = torch.cat((coords.new_tensor([[1, 1, 999, 999]]), coords))
            boxes.append(page.expand(batch, -1, -1))
            masks.append(coords.new_ones((batch, page.size(0))))
            positions.append(torch.arange(page.size(0), device=grid.device))
        if not states:
            raise ValueError("Supply document tokens or pixels")
        hidden = torch.cat(states, 1)
        if pixel_values is not None:
            hidden = m.LayerNorm(hidden)
        xy = torch.cat(boxes, 1)
        bias = _bias(torch.cat(positions)[None], m.encoder.rel_pos_bias, c.max_rel_pos)
        bias = bias + _bias(xy[..., 0], m.encoder.rel_pos_x_bias, c.max_rel_2d_pos)
        bias = bias + _bias(xy[..., 3], m.encoder.rel_pos_y_bias, c.max_rel_2d_pos)
        bias = bias * (c.hidden_size // c.attn_heads)**-0.5
        mask = torch.cat(masks, 1)[:, None, None, :].bool()
        return m.encoder(hidden, attention_mask=bias.masked_fill(~mask, torch.finfo(hidden.dtype).min))


class LayoutLMv3ForTokenClassification(LayoutLMv3Model):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        if config.num_labels > 10:
            raise ValueError("LayoutLMv3 requires a linear token head with at most ten labels")
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, bbox=None, pixel_values=None, attention_mask=None, token_type_ids=None, **kwargs):
        if input_ids is None:
            raise ValueError("LayoutLMv3 token classification requires input_ids")
        encoded = super().forward(input_ids, bbox, pixel_values, attention_mask, token_type_ids, **kwargs)
        text = encoded.last_hidden_state[:, :input_ids.size(1)]
        return TokenClassifierOutput(logits=self.classifier(self.dropout(text)))


class LayoutLMv3ForQuestionAnswering(LayoutLMv3Model):
    objective = Objective.QUESTION_ANSWERING
    def __init__(self, config):
        if config.num_labels != 2:
            raise ValueError("LayoutLMv3 QA requires start and end labels")
        super().__init__(config)
        self.qa_outputs = nn.Module()
        self.qa_outputs.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.qa_outputs.out_proj = nn.Linear(config.hidden_size, 2)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.post_init()

    def forward(self, input_ids=None, bbox=None, pixel_values=None, attention_mask=None, token_type_ids=None, **kwargs):
        encoded = super().forward(input_ids, bbox, pixel_values, attention_mask, token_type_ids, **kwargs)
        hidden = self.qa_outputs.dense(self.dropout(encoded.last_hidden_state)).tanh()
        start, end = self.qa_outputs.out_proj(self.dropout(hidden)).unbind(-1)
        return QuestionAnsweringModelOutput(start_logits=start.contiguous(), end_logits=end.contiguous())


class LayoutLMv3ForSequenceClassification(LayoutLMv3Model):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = RobertaClassificationHead(config)
        self.post_init()

    def forward(self, input_ids=None, bbox=None, pixel_values=None, attention_mask=None, token_type_ids=None, **kwargs):
        encoded = super().forward(input_ids, bbox, pixel_values, attention_mask, token_type_ids, **kwargs)
        return SequenceClassifierOutput(logits=self.classifier(encoded.last_hidden_state))
