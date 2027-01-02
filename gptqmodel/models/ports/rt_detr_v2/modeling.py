# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native RT-DETRv2 ResNet-vd detection with iterative box refinement."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN

from ..d_fine.decoder import DFineCrossAttn, RegressionHead
from ..d_fine.encoder import (
    DFineConv,
    DFineCSP,
    DFineEncoderLayer,
    DFineFeedForward,
    DFineHybridEncoder,
    DFineSelfAttn,
    FrozenBatchNorm,
)
from ..d_fine.modeling import DFineDetectionOutput, encoder_anchors
from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple, merge_with_config_defaults
from .configuration import RTDetrConfig, RTDetrV2Config


def _frozen_conv(config, inputs, outputs, kernel, *, stride=1, activation=None):
    layer = DFineConv(config, inputs, outputs, kernel, stride=stride)
    layer.norm = FrozenBatchNorm(outputs)
    layer.activation = ACT2FN[activation] if activation is not None else nn.Identity()
    return layer


class ResNetVdBlock(nn.Module):
    def __init__(self, config, inputs, outputs, *, stride, project):
        super().__init__()
        self.convolutions = nn.Sequential(
            _frozen_conv(config, inputs, outputs, 3, stride=stride, activation="relu"),
            _frozen_conv(config, outputs, outputs, 3),
        )
        self.shortcut = nn.Identity()
        if project:
            projection = _frozen_conv(config, inputs, outputs, 1)
            self.shortcut = (nn.Sequential(nn.AvgPool2d(2, 2, ceil_mode=True), projection)
                             if stride == 2 else projection)
        self.activation = ACT2FN[config.backbone_config.hidden_act]

    def forward(self, image):
        return self.activation(self.convolutions(image) + self.shortcut(image))


class RTDetrV2Backbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        backbone = config.backbone_config
        width = backbone.embedding_size
        half = width // 2
        activation = backbone.hidden_act
        self.stem = nn.Sequential(
            _frozen_conv(config, backbone.channels, half, 3, stride=2, activation=activation),
            _frozen_conv(config, half, half, 3, activation=activation),
            _frozen_conv(config, half, width, 3, activation=activation),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.stages = nn.ModuleList()
        for index, (outputs, depth) in enumerate(zip(backbone.hidden_sizes, backbone.depths, strict=True)):
            first = ResNetVdBlock(config, width, outputs, stride=2 if index else 1, project=True)
            tail = (ResNetVdBlock(config, outputs, outputs, stride=1, project=False) for _ in range(depth - 1))
            self.stages.append(nn.Sequential(first, *tail))
            width = outputs
        self.feature_indices = backbone.feature_indices

    def forward(self, image):
        features = []
        state = self.stem(image)
        for index, stage in enumerate(self.stages):
            state = stage(state)
            if index in self.feature_indices:
                features.append(state)
        return features


class RTDetrV2Fusion(DFineCSP):
    def __init__(self, config):
        width = config.encoder_hidden_dim
        inner = int(config.hidden_expansion * width)
        super().__init__(config, 2 * width, inner)
        self.conv3 = DFineConv(config, inner, width, 1, activate=True) if inner != width else nn.Identity()

    def forward(self, state):
        return self.conv3(super().forward(state))


class RTDetrV2HybridEncoder(DFineHybridEncoder):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(DFineEncoderLayer(config) for _ in range(config.layers_hidden))
        self.feature_index = config.encode_proj_layers[0]
        self.position_temperature = config.positional_encoding_temperature
        self.eval_size = config.eval_size
        width = config.encoder_hidden_dim
        stages = config.feature_levels - 1
        self.lateral_convs = nn.ModuleList(DFineConv(config, width, width, 1, activate=True) for _ in range(stages))
        self.fpn_blocks = nn.ModuleList(RTDetrV2Fusion(config) for _ in range(stages))
        self.downsample_convs = nn.ModuleList(
            DFineConv(config, width, width, 3, stride=2, activate=True) for _ in range(stages)
        )
        self.pan_blocks = nn.ModuleList(RTDetrV2Fusion(config) for _ in range(stages))


class RTDetrV2CrossAttn(DFineCrossAttn):
    def __init__(self, config):
        fixed_points = config.decoder_n_points if isinstance(config, RTDetrConfig) else None
        super().__init__(config, fixed_points=fixed_points)
        width = config.hidden_size
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, state, memory, boxes, spatial_shapes):
        return self.out(super().forward(state, self.v(memory), boxes, spatial_shapes))


class RTDetrV2DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, epsilon = config.hidden_size, config.layer_norm_eps
        self.self_attn = DFineSelfAttn(config, width, config.decoder_attention_heads, config.attention_dropout)
        self.cross_attn = RTDetrV2CrossAttn(config)
        self.input_layernorm = nn.LayerNorm(width, eps=epsilon)
        self.cross_attn_layer_norm = nn.LayerNorm(width, eps=epsilon)
        self.pre_mlp_layernorm = nn.LayerNorm(width, eps=epsilon)
        self.mlp = DFineFeedForward(width, config.decoder_ffn_dim, config.decoder_activation_function)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, state, position, memory, boxes, shapes):
        state = self.input_layernorm(state + self.dropout(self.self_attn(state, position)))
        cross = self.cross_attn(state + position, memory, boxes, shapes)
        state = self.cross_attn_layer_norm(state + self.dropout(cross))
        return self.pre_mlp_layernorm(state + self.mlp(state))


class BoxRefinement(nn.Module):
    coordinates = 4

    @staticmethod
    def sampling_boxes(boxes):
        return boxes

    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.layers = nn.ModuleList(RTDetrV2DecoderLayer(config) for _ in range(config.decoder_layers))
        self.query_pos_head = RegressionHead(self.coordinates, 2 * width, width, 2)

    def refine(self, state, boxes, memory, spatial_shapes, regressors):
        for layer, regression in zip(self.layers, regressors, strict=True):
            positions = self.query_pos_head(boxes)
            state = layer(state, positions, memory, self.sampling_boxes(boxes), spatial_shapes)
            updated = (regression(state) + inverse_sigmoid(boxes)).sigmoid()
            yield state, updated
            boxes = updated.detach()


def inverse_sigmoid(boxes):
    coordinates = boxes.clamp(0, 1)
    return (coordinates.clamp_min(1e-5) / (1 - coordinates).clamp_min(1e-5)).log()


class RTDetrV2Decoder(BoxRefinement):
    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_size
        self.bbox_embed = nn.ModuleList(RegressionHead(width, width, self.coordinates, 3) for _ in self.layers)
        self.class_embed = nn.ModuleList(nn.Linear(width, config.num_labels) for _ in self.layers)

    def forward(self, state, boxes, memory, spatial_shapes):
        captured, scores, predicted = [], [], []
        steps = self.refine(state, boxes, memory, spatial_shapes, self.bbox_embed)
        for (state, updated), classifier in zip(steps, self.class_embed, strict=True):
            captured.append(state)
            scores.append(classifier(state))
            predicted.append(updated)
        return tuple(torch.stack(values, dim=1) for values in (captured, scores, predicted))


@dataclass
class RTDetrV2DetectionOutput(DFineDetectionOutput):
    intermediate_hidden_states: torch.Tensor | None = None
    intermediate_logits: torch.Tensor | None = None
    intermediate_reference_points: torch.Tensor | None = None
    encoder_last_hidden_state: tuple[torch.Tensor, ...] | None = None


class RTDetrV2Detector(nn.Module):
    backbone_class = RTDetrV2Backbone
    denoising_padding = 1
    decoder_class = RTDetrV2Decoder
    anchors = staticmethod(encoder_anchors)

    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.backbone = self.backbone_class(config)
        self.encoder_input_proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(inputs, config.encoder_hidden_dim, 1, bias=False),
                          nn.BatchNorm2d(config.encoder_hidden_dim))
            for inputs in config.encoder_in_channels
        )
        self.encoder = RTDetrV2HybridEncoder(config)
        self.decoder_input_proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(inputs, width, 1, bias=False), nn.BatchNorm2d(width, eps=config.batch_norm_eps))
            for inputs in config.decoder_in_channels
        )
        self.enc_output = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width, eps=config.layer_norm_eps))
        self.enc_score_head = nn.Linear(width, config.num_labels)
        self.enc_bbox_head = RegressionHead(width, width, self.decoder_class.coordinates, 3)
        self.decoder = self.decoder_class(config)
        self.denoising_class_embed = (nn.Embedding(config.num_labels + self.denoising_padding, width,
                                                   padding_idx=config.num_labels if self.denoising_padding else None)
                                      if config.denoising else None)
        self.weight_embedding = nn.Embedding(config.queries, width) if config.learn_initial_query else None

    def encode(self, pixels):
        features = [projection(source) for projection, source in zip(
            self.encoder_input_proj, self.backbone(pixels), strict=True,
        )]
        return self.encoder(features)

    def forward(self, pixels):
        encoded = self.encode(pixels)
        memory, spatial_shapes, queries, boxes, scores, _, _ = self.proposals(encoded)
        states, logits, predicted = self.decoder(queries, boxes.detach(), memory, spatial_shapes)
        return RTDetrV2DetectionOutput(
            logits=logits[:, -1], pred_boxes=predicted[:, -1], last_hidden_state=states[:, -1],
            enc_topk_logits=scores, enc_topk_bboxes=boxes, intermediate_hidden_states=states,
            intermediate_logits=logits, intermediate_reference_points=predicted,
            encoder_last_hidden_state=tuple(encoded),
        )

    def proposals(self, encoded, *, raw_boxes=False):
        multiscale = [projection(source) for projection, source in zip(
            self.decoder_input_proj, encoded, strict=True,
        )]
        spatial_shapes = tuple(source.shape[-2:] for source in multiscale)
        memory = torch.cat([source.flatten(2).transpose(1, 2) for source in multiscale], dim=1)
        if memory.shape[1] < self.config.queries:
            raise ValueError("RT-DETRv2 image is too small for the configured object query count")
        anchors, valid = self.anchors(spatial_shapes, memory)
        proposals = self.enc_output(memory * valid.to(memory))
        class_scores = self.enc_score_head(proposals)
        coordinates = self.enc_bbox_head(proposals) + anchors
        indices = class_scores.amax(dim=-1).topk(self.config.queries, dim=1).indices.unsqueeze(-1)
        boxes = coordinates.gather(1, indices.expand(-1, -1, coordinates.shape[-1]))
        if not raw_boxes:
            boxes = boxes.sigmoid()
        scores = class_scores.gather(1, indices.expand(-1, -1, class_scores.shape[-1]))
        if self.weight_embedding is None:
            queries = proposals.gather(1, indices.expand(-1, -1, proposals.shape[-1])).detach()
        else:
            queries = self.weight_embedding.weight.unsqueeze(0).expand(memory.shape[0], -1, -1)
        return memory, spatial_shapes, queries, boxes, scores, class_scores, coordinates


class RTDetrV2ForObjectDetection(TypedModelBase):
    config_class = RTDetrV2Config
    main_input_name = "pixel_values"
    attn_features = SDPA
    no_split_modules = ["DFineEncoderLayer", "RTDetrV2DecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self._build_model(config)
        self.post_init()

    def _build_model(self, config):
        self.model = RTDetrV2Detector(config)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, pixel_values, pixel_mask=None, labels=None, **kwargs):
        if labels is not None:
            raise ValueError("RT-DETR supports object detection inference and activation calibration")
        if pixel_values.ndim != 4 or not pixel_values.numel() or any(dim % 32 for dim in pixel_values.shape[-2:]):
            raise ValueError("RT-DETR requires nonempty BCHW images with height and width divisible by 32")
        return self.model(pixel_values)


class RTDetrForObjectDetection(RTDetrV2ForObjectDetection):
    config_class = RTDetrConfig


@dataclass
class RTDetrV2ModelOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    intermediate_hidden_states: torch.Tensor | None = None
    intermediate_logits: tuple | None = None
    intermediate_reference_points: torch.Tensor | None = None
    encoder_last_hidden_state: list[torch.Tensor] | None = None
    init_reference_points: torch.Tensor | None = None
    enc_topk_logits: torch.Tensor | None = None
    enc_topk_bboxes: torch.Tensor | None = None
    enc_outputs_class: torch.Tensor | None = None
    enc_outputs_coord_logits: torch.Tensor | None = None


class RTDetrV2Features(RTDetrV2Detector):
    decoder_class = BoxRefinement

    def forward(self, pixels):
        encoded = self.encode(pixels)
        memory, shapes, state, raw_boxes, scores, classes, coordinates = self.proposals(encoded, raw_boxes=True)
        boxes = raw_boxes.sigmoid()
        # Without detector heads, every decoder layer uses the initial proposals.
        references = boxes.detach()
        positions = self.decoder.query_pos_head(references)
        states = []
        for layer in self.decoder.layers:
            state = layer(state, positions, memory, references, shapes)
            states.append(state)
        return RTDetrV2ModelOutput(
            last_hidden_state=state, intermediate_hidden_states=torch.stack(states, dim=1),
            intermediate_logits=(), intermediate_reference_points=references[:, None].expand(-1, len(states), -1, -1),
            encoder_last_hidden_state=list(encoded), init_reference_points=raw_boxes.detach(),
            enc_topk_logits=scores, enc_topk_bboxes=boxes, enc_outputs_class=classes,
            enc_outputs_coord_logits=coordinates,
        )


class RTDetrV2Model(RTDetrV2ForObjectDetection):
    def _build_model(self, config):
        self.model = RTDetrV2Features(config)
