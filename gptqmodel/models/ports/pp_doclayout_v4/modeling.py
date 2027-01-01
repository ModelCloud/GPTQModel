# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Page quadrilaterals, successor links, pairwise order and geometric correction."""

from dataclasses import dataclass, fields

import torch
from torch import nn

from ..d_fine.modeling import encoder_anchors
from ..pp_doclayout_v2.modeling import LayoutDetector
from ..rt_detr_v2.modeling import RTDetrV2Decoder, RTDetrV2DetectionOutput, RTDetrV2ForObjectDetection
from ..runtime import ModelOutput, can_return_tuple
from .configuration import PPDocLayoutV4Config


@dataclass
class LayoutOutput(RTDetrV2DetectionOutput):
    init_reference_points: torch.Tensor | None = None
    enc_outputs_class: torch.Tensor | None = None
    enc_outputs_coord_logits: torch.Tensor | None = None
    warp_params: torch.Tensor | None = None
    relative_order_logits: torch.Tensor | None = None
    successor_order_logits: torch.Tensor | None = None


class PolygonDecoder(RTDetrV2Decoder):
    coordinates = 10

    @staticmethod
    def sampling_boxes(boxes):
        vertices = boxes[..., 2:].unflatten(-1, (4, 2)) - 0.5
        extent = vertices.amax(-2) - vertices.amin(-2)
        return torch.cat((boxes[..., :2], extent), dim=-1)


class OrderScores(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.proj = nn.ModuleList(nn.Linear(width, width) for _ in range(config.decoder_layers))
        self.q = nn.Linear(width, config.global_pointer_head_size)
        self.k = nn.Linear(width, config.global_pointer_head_size)
        self.dropout = nn.Dropout(config.gp_dropout_value)

    def forward(self, state):
        features = self.proj[-1](state)
        query = self.dropout(self.q(features))
        key = self.dropout(self.k(features))
        return (query @ key.transpose(-1, -2)) * self.q.out_features ** -0.5


class OrderFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.a = nn.Parameter(torch.full((1,), config.s2r_a_init))
        self.config = config

    def forward(self, scores, successors):
        edges = successors.sigmoid()
        edges = edges / edges.sum(-1, keepdim=True).clamp_min(1)
        paths = edges
        for _ in range(1, self.config.s2r_steps):
            paths = edges + (paths @ edges) * self.config.s2r_damping
        return self.a * (paths - paths.transpose(-1, -2)) + self.config.s2r_b_init * (
            scores - scores.transpose(-1, -2)
        )


class PageWarp(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.deform_conv_width
        bins, limit = config.deform_kbins, config.deform_krange
        self.register_buffer("bin_centers", torch.linspace(-limit, limit, bins))
        layers = []
        inputs = config.encoder_hidden_dim + 2
        for dilation in (1, 2, 4):
            layers.extend((nn.Conv2d(inputs, width, 3, dilation=dilation, padding=dilation), nn.ReLU()))
            inputs = width
        self.body = nn.Sequential(*layers, nn.Conv2d(width, 7 + 2 * bins, 1))

    def forward(self, features):
        axes = [torch.linspace(-1, 1, length, device=features.device, dtype=features.dtype)
                for length in features.shape[-2:]]
        y, x = torch.meshgrid(*axes, indexing="ij")
        position = torch.stack((x, y)).expand(features.shape[0], -1, -1, -1)
        maps = self.body(torch.cat((features, position), dim=1)).flatten(2).float()
        pooled = (maps[:, :1].softmax(-1) * maps[:, 1:]).sum(-1)
        bins = self.bin_centers.numel()
        rotation, angles, horizontal, vertical = pooled.split((4, 2, bins, bins), dim=-1)
        turns = rotation.softmax(-1)
        angle = (turns.argmax(-1).to(features) * 90 + angles[:, 0] * 45 + 180) % 360 - 180
        centers = self.bin_centers.float()
        kx, ky = [(axis.softmax(-1) * centers).sum(-1) for axis in (horizontal, vertical)]
        return torch.stack((angle, turns.amax(-1), angles[:, 1] * 45, kx, ky), dim=-1)


class PageDetector(LayoutDetector):
    decoder_class = PolygonDecoder

    def __init__(self, config):
        super().__init__(config)
        self.successor = OrderScores(config)
        self.relative = OrderScores(config)
        self.s2r_fusion = OrderFusion(config)
        self.deform_head = PageWarp(config)

    @staticmethod
    def anchors(spatial_shapes, memory):
        return encoder_anchors(spatial_shapes, memory, quadrilateral=True)

    def forward(self, pixels):
        features = [projection(source) for projection, source in zip(
            self.encoder_input_proj, self.backbone(pixels), strict=True,
        )]
        encoded = self.encoder(features)
        memory, shapes, queries, initial, scores, classes, coordinates = self.proposals(encoded, raw_boxes=True)
        boxes = initial.sigmoid()
        states, logits, predicted = self.decoder(queries, boxes.detach(), memory, shapes)
        last = states[:, -1]
        successors = self.successor(last) - torch.eye(last.shape[1], device=last.device, dtype=last.dtype) * 10000
        return LayoutOutput(
            logits=logits[:, -1], pred_boxes=predicted[:, -1], last_hidden_state=last,
            enc_topk_logits=scores, enc_topk_bboxes=boxes, intermediate_hidden_states=states,
            intermediate_reference_points=predicted, encoder_last_hidden_state=tuple(encoded),
            init_reference_points=initial, enc_outputs_class=classes, enc_outputs_coord_logits=coordinates,
            warp_params=self.deform_head(encoded[self.config.deform_level]),
            successor_order_logits=successors, relative_order_logits=self.s2r_fusion(self.relative(last), successors),
        )


class PPDocLayoutV4ForObjectDetection(RTDetrV2ForObjectDetection):
    config_class = PPDocLayoutV4Config

    def _build_model(self, config):
        self.model = PageDetector(config)


@dataclass
class PageFeatures(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    intermediate_hidden_states: torch.Tensor | None = None
    intermediate_reference_points: torch.Tensor | None = None
    encoder_last_hidden_state: list[torch.Tensor] | None = None
    init_reference_points: torch.Tensor | None = None
    enc_topk_logits: torch.Tensor | None = None
    enc_topk_bboxes: torch.Tensor | None = None
    enc_outputs_class: torch.Tensor | None = None
    enc_outputs_coord_logits: torch.Tensor | None = None
    warp_params: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    relative_order_logits: torch.Tensor | None = None
    successor_order_logits: torch.Tensor | None = None


class PPDocLayoutV4Model(PPDocLayoutV4ForObjectDetection):
    """Expose all decoder stages and page features in standalone output order."""

    @can_return_tuple
    def forward(self, pixel_values, pixel_mask=None, **kwargs):
        output = super().forward(pixel_values, pixel_mask=pixel_mask, return_dict=True, **kwargs)
        features = {field.name: output[field.name] for field in fields(PageFeatures)}
        features["encoder_last_hidden_state"] = list(output.encoder_last_hidden_state)
        return PageFeatures(**features)
