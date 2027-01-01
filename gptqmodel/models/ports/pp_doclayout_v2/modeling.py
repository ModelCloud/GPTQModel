# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native document layout detector and reading order prediction."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..d_fine.encoder import DFineBackbone, DFineFeedForward, DFineSelfAttn
from ..rt_detr_v2.modeling import BoxRefinement, RTDetrV2DetectionOutput, RTDetrV2Detector, RTDetrV2ForObjectDetection
from ..runtime import GradientCheckpointingLayer, ModelOutput, can_return_tuple, merge_with_config_defaults
from ..runtime.image_transforms import center_to_corners_format
from .configuration import PPDocLayoutV2Config


@dataclass
class PPDocLayoutV2DetectionOutput(RTDetrV2DetectionOutput):
    order_logits: torch.Tensor | None = None


class LayoutDetector(RTDetrV2Detector):
    backbone_class = DFineBackbone
    denoising_padding = 0


class RegionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.word_embeddings = nn.Embedding(config.vocab, width, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, width, padding_idx=config.pad_token_id)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, width)
        limit = config.max_2d_position_embeddings
        self.x_position_embeddings = nn.Embedding(limit, config.coordinate_size)
        self.y_position_embeddings = nn.Embedding(limit, config.coordinate_size)
        self.w_position_embeddings = nn.Embedding(limit, config.shape_size)
        self.h_position_embeddings = nn.Embedding(limit, config.shape_size)
        self.spatial_proj = nn.Linear(4 * config.coordinate_size + 2 * config.shape_size, width)
        self.norm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def forward(self, boxes, labels, lengths):
        cfg = self.config
        indices = torch.arange(boxes.shape[1], device=boxes.device).expand(boxes.shape[:2])
        end = lengths[:, None] + 1
        ids = torch.where(indices < end, cfg.pred_token_id, cfg.pad_token_id)
        ids = torch.where(indices == end, cfg.end_token_id, ids)
        ids[:, 0] = cfg.start_token_id
        positions = cfg.pad_token_id + (indices + 1) * (indices <= end)
        text = self.word_embeddings(ids) + self.token_type_embeddings(torch.zeros_like(ids))
        left, top, right, bottom = boxes.long().clamp(0, cfg.max_2d_position_embeddings - 1).unbind(-1)
        spatial = torch.cat((
            self.x_position_embeddings(left), self.y_position_embeddings(top),
            self.x_position_embeddings(right), self.y_position_embeddings(bottom),
            self.h_position_embeddings(bottom - top), self.w_position_embeddings(right - left),
        ), dim=-1)
        combined = text + self.position_embeddings(positions) + self.spatial_proj(spatial)
        return self.norm(combined + F.pad(labels, (0, 0, 1, 1))), indices <= end


class OrderAttn(DFineSelfAttn):
    def forward(self, states, bias):
        return self._attend(states, states, states, mask=bias)


class OrderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.self_attn = OrderAttn(config, width, config.attn_heads, 0.0)
        self.input_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = DFineFeedForward(width, config.intermediate_size, config.hidden_act)
        self.pre_mlp_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def forward(self, states, bias):
        states = self.input_layernorm(states + self.self_attn(states, bias))
        return self.pre_mlp_layernorm(states + self.mlp(states))


class ReadingOrder(nn.Module):
    """Compare all pairs of page regions using position-biased self-attention."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = RegionEmbeddings(config)
        self.label_embeddings = nn.Embedding(config.classes, config.hidden_size)
        self.label_features_projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.relation_projection = nn.Conv2d(4 * config.relation_bias_embed_dim, config.attn_heads, 1)
        self.layers = nn.ModuleList(OrderLayer(config) for _ in range(config.layers_hidden))
        self.fused_qk = nn.Linear(config.hidden_size, 2 * config.global_pointer_head_size)

    def relation_bias(self, boxes, valid, dtype):
        compute_dtype = torch.float32 if boxes.dtype == torch.float16 else boxes.dtype
        boxes = boxes.to(compute_dtype)
        start, end = boxes.chunk(2, dim=-1)
        center = (start + end) / 2
        width = (end - start).clamp_min(1e-3)
        delta = (center.unsqueeze(2) - center.unsqueeze(1)).abs()
        source = width.unsqueeze(2) + 1e-5
        target = width.unsqueeze(1) + 1e-5
        distance = torch.log(delta / source + 1.0)
        ratio = torch.log(source / target)
        geometry = torch.cat((distance, ratio), dim=-1)
        dim = self.config.relation_bias_embed_dim
        frequencies = torch.arange(0, dim, 2, device=boxes.device, dtype=torch.float32) / (dim // 2)
        inverse_frequency = (1.0 / (self.config.relation_bias_theta ** frequencies)).to(compute_dtype)
        embedding = (geometry * self.config.relation_bias_scale).unsqueeze(-1) * inverse_frequency
        features = torch.cat((embedding.sin(), embedding.cos()), dim=-1).flatten(-2).movedim(-1, 1)
        bias = self.relation_projection(features.to(dtype))
        return bias.masked_fill(~valid[:, None, None, :], torch.finfo(dtype).min)

    def forward(self, boxes, labels, mask):
        boxes = F.pad(boxes, (0, 0, 1, 1))
        features = self.label_features_projection(self.label_embeddings(labels))
        states, valid = self.embeddings(boxes, features, mask.sum(-1))
        bias = self.relation_bias(boxes, valid, states.dtype)
        for layer in self.layers:
            states = layer(states, bias)
        q, k = self.fused_qk(states[:, 1:-1]).chunk(2, dim=-1)
        scores = (q @ k.transpose(1, 2)) * self.config.global_pointer_head_size ** -0.5
        if self.config.tril_mask:
            scores = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).tril(), -10000.0)
        return scores


class PPDocLayoutV2ForObjectDetection(RTDetrV2ForObjectDetection):
    config_class = PPDocLayoutV2Config

    def _build_model(self, config):
        self.model = LayoutDetector(config)
        self.reading_order = ReadingOrder(config.reading_order_config)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, pixel_values, pixel_mask=None, labels=None, **kwargs):
        outputs = super().forward(pixel_values, pixel_mask=pixel_mask, labels=labels, return_dict=True)
        scores, classes = outputs.logits.sigmoid().max(-1)
        mask = scores >= scores.new_tensor(self.config.class_thresholds)[classes]
        # Match the released query permutation, including the unselected tail.
        indices = mask.int().argsort(dim=-1, descending=True)
        active = mask.gather(1, indices)
        for key in ("logits", "pred_boxes"):
            value = outputs[key]
            outputs[key] = value.gather(1, indices.unsqueeze(-1).expand_as(value))
        corners = (center_to_corners_format(outputs.pred_boxes) * 1000).clamp_(0.0, 1000.0)
        order = classes.new_tensor(self.config.class_order)[classes.gather(1, indices) * active]
        order_logits = self.reading_order(corners * active.unsqueeze(-1), order, mask)
        return PPDocLayoutV2DetectionOutput(**outputs, order_logits=order_logits)


@dataclass
class LayoutFeatures(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    intermediate_hidden_states: torch.Tensor | None = None
    intermediate_logits: tuple | None = None
    intermediate_reference_points: torch.Tensor | None = None
    encoder_last_hidden_state: list | None = None
    init_reference_points: torch.Tensor | None = None
    enc_topk_logits: torch.Tensor | None = None
    enc_topk_bboxes: torch.Tensor | None = None
    enc_outputs_class: torch.Tensor | None = None
    enc_outputs_coord_logits: torch.Tensor | None = None


class LayoutFeatureDetector(LayoutDetector):
    decoder_class = BoxRefinement

    def forward(self, pixels):
        features = [projection(source) for projection, source in zip(
            self.encoder_input_proj, self.backbone(pixels), strict=True,
        )]
        encoded = self.encoder(features)
        memory, shapes, state, initial, scores, classes, coordinates = self.proposals(encoded, raw_boxes=True)
        # Without a box regression head, every decoder layer samples the same proposals.
        boxes = initial.detach().sigmoid()
        position = self.decoder.query_pos_head(boxes)
        states = []
        for layer in self.decoder.layers:
            state = layer(state, position, memory, boxes, shapes)
            states.append(state)
        return LayoutFeatures(
            last_hidden_state=state,
            intermediate_hidden_states=torch.stack(states, dim=1),
            intermediate_logits=(),
            intermediate_reference_points=boxes[:, None].expand(-1, len(states), -1, -1),
            encoder_last_hidden_state=encoded,
            init_reference_points=initial,
            enc_topk_logits=scores,
            enc_topk_bboxes=boxes,
            enc_outputs_class=classes,
            enc_outputs_coord_logits=coordinates,
        )


class PPDocLayoutV2Model(RTDetrV2ForObjectDetection):
    config_class = PPDocLayoutV2Config

    def _build_model(self, config):
        self.model = LayoutFeatureDetector(config)
