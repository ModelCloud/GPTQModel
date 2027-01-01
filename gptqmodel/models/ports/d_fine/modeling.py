# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""D-FINE detection with package-owned feature extraction and box refinement."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import SDPA

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple, merge_with_config_defaults
from .configuration import DFineConfig
from .decoder import DFineDecoder, RegressionHead
from .encoder import DFineBackbone, DFineHybridEncoder


@dataclass
class DFineDetectionOutput(ModelOutput):
    logits: torch.Tensor | None = None
    pred_boxes: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    enc_topk_logits: torch.Tensor | None = None
    enc_topk_bboxes: torch.Tensor | None = None


def encoder_anchors(spatial_shapes, memory, *, quadrilateral=False):
    options = {"device": memory.device, "dtype": memory.dtype}
    levels = []
    for level, (height, width) in enumerate(spatial_shapes):
        y, x = torch.meshgrid(torch.arange(height, **options), torch.arange(width, **options), indexing="ij")
        centers = torch.stack(((x + 0.5) / width, (y + 0.5) / height), dim=-1)
        dimensions = torch.full_like(centers, 0.05 * (2 ** level))
        if quadrilateral:
            radius = 0.025 * (2 ** level)
            low, high = 0.5 - radius, 0.5 + radius
            corners = centers.new_tensor((low, low, high, low, high, high, low, high))
            dimensions = corners.expand(height, width, -1)
        levels.append(torch.cat((centers, dimensions), dim=-1).flatten(0, 1))
    anchors = torch.cat(levels).unsqueeze(0)
    valid = ((anchors > 0.01) & (anchors < 0.99)).all(dim=-1, keepdim=True)
    logits = (anchors / (1 - anchors)).log().masked_fill(~valid, torch.finfo(anchors.dtype).max)
    return logits, valid


class DFineDetector(nn.Module):
    encoder_class = DFineHybridEncoder
    decoder_class = DFineDecoder

    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.backbone = DFineBackbone(config)
        self.encoder_input_proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(inputs, config.encoder_hidden_dim, 1, bias=False),
                          nn.BatchNorm2d(config.encoder_hidden_dim))
            for inputs in config.encoder_in_channels
        )
        self.encoder = self.encoder_class(config)
        self.decoder_input_proj = nn.ModuleList(
            nn.Identity() if inputs == width else nn.Sequential(
                nn.Conv2d(inputs, width, 1, bias=False), nn.BatchNorm2d(width, eps=config.batch_norm_eps),
            )
            for inputs in config.decoder_in_channels
        )
        self.enc_output = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width, eps=config.layer_norm_eps))
        self.enc_score_head = nn.Linear(width, config.num_labels)
        self.enc_bbox_head = RegressionHead(width, width, 4, 3)
        self.decoder = self.decoder_class(config)
        self.denoising_class_embed = (nn.Embedding(config.num_labels + 1, width, padding_idx=config.num_labels)
                                      if config.num_denoising else None)
        self.weight_embedding = nn.Embedding(config.num_queries, width) if config.learn_initial_query else None

    def prepare_queries(self, pixel_values):
        feature_maps = [project(state) for project, state in zip(
            self.encoder_input_proj, self.backbone(pixel_values), strict=True,
        )]
        encoded = self.encoder(feature_maps)
        decoder_maps = [project(state) for project, state in zip(self.decoder_input_proj, encoded, strict=True)]
        spatial_shapes = tuple(value.shape[-2:] for value in decoder_maps)
        memory = torch.cat([image.flatten(2).transpose(1, 2) for image in decoder_maps], dim=1)
        if memory.shape[1] < self.config.num_queries:
            raise ValueError("D-FINE image is too small for the configured object query count")
        anchors, valid = encoder_anchors(spatial_shapes, memory)
        proposal_states = self.enc_output(memory * valid.to(memory.dtype))
        rankings = self.enc_score_head(proposal_states)
        proposal_boxes = self.enc_bbox_head(proposal_states) + anchors
        query_indices = rankings.amax(-1).topk(self.config.num_queries, dim=1).indices.unsqueeze(-1)
        initial = proposal_boxes.gather(1, query_indices.expand(-1, -1, 4))
        scores = rankings.gather(1, query_indices.expand(-1, -1, rankings.shape[-1]))
        if self.weight_embedding is None:
            queries = proposal_states.gather(1, query_indices.expand(-1, -1, proposal_states.shape[-1]))
        else:
            queries = self.weight_embedding.weight.unsqueeze(0).expand(memory.shape[0], -1, -1)
        return queries, initial.sigmoid(), memory, spatial_shapes, scores, encoded, rankings, proposal_boxes, initial

    def forward(self, pixel_values):
        queries, boxes, memory, spatial_shapes, scores, *_ = self.prepare_queries(pixel_values)
        state, logits, predicted = self.decoder(queries, boxes, memory, spatial_shapes)
        return DFineDetectionOutput(
            logits=logits, pred_boxes=predicted, last_hidden_state=state,
            enc_topk_logits=scores, enc_topk_bboxes=boxes,
        )


class DFineForObjectDetection(TypedModelBase):
    config_class = DFineConfig
    detector_class = DFineDetector
    main_input_name = "pixel_values"
    attn_features = SDPA
    no_split_modules = ["DFineEncoderLayer", "DFineDecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.model = self.detector_class(config)
        self.post_init()

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, pixel_values, pixel_mask=None, labels=None, **kwargs):
        if labels is not None:
            raise ValueError("D-FINE supports detection inference and activation calibration")
        if pixel_values.ndim != 4 or pixel_values.shape[0] < 1 or min(pixel_values.shape[-2:]) < 1:
            raise ValueError("D-FINE requires a nonempty batch of BCHW images")
        return self.model(pixel_values)
