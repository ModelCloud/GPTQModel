# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DAB-DETR scales spatial keys and updates four-coordinate object anchors."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.attention import eager_attn

from ..conditional_detr.modeling import ConditionalDetrAttn, ConditionalDetrLayer
from ..d_fine.decoder import RegressionHead
from ..detr.modeling import DetrAttn, DetrBackbone, DetrForObjectDetection, DetrLayer, DetrOutput, spatial_inputs
from ..model_entry import TypedModelBase
from .configuration import DabDetrConfig


class DabDetrAttn(DetrAttn):
    eager_attn_forward = staticmethod(eager_attn)


class DabDetrEncoderLayer(DetrLayer):
    attn_cls = DabDetrAttn

    def forward(self, hidden_states, *, position_embeddings, attention_mask, scale_weights, **kwargs):
        w1, b1, w2, b2 = scale_weights
        scale = F.linear(F.linear(hidden_states, w1, b1).relu(), w2, b2)
        return super().forward(
            hidden_states, position_embeddings=position_embeddings * scale, attention_mask=attention_mask
        )


class DabDetrEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.layers = nn.ModuleList(DabDetrEncoderLayer(config, False) for _ in range(config.layers_hidden))
        self.query_scale = RegressionHead(width, width, width, 2)

    def forward(self, state, positions, mask):
        # Replay must recompute the shared scale on each layer's current input.
        first, second = self.query_scale.layers
        weights = (first.weight, first.bias, second.weight, second.bias)
        for layer in self.layers:
            state = layer(state, position_embeddings=positions, attention_mask=mask, scale_weights=weights)
        return state


def anchor_embedding(boxes, width):
    count = width // 4
    freq = 10000 ** (torch.arange(count, device=boxes.device, dtype=torch.float32) / count)
    angles = boxes[..., [1, 0, 2, 3]].unsqueeze(-1) * math.tau / freq
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-3).to(boxes.dtype)


class DabDetrDecoderAttn(ConditionalDetrAttn):
    eager_attn_forward = staticmethod(eager_attn)


class DabDetrDecoderLayer(ConditionalDetrLayer):
    attn_cls = DabDetrDecoderAttn


class DabDetrDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.layers = nn.ModuleList(DabDetrDecoderLayer(config, i == 0) for i in range(config.decoder_layers))
        self.layernorm = nn.LayerNorm(width)
        self.query_scale = RegressionHead(width, width, width, 2)
        self.ref_point_head = RegressionHead(2 * width, width, width, 2)
        self.ref_anchor_head = RegressionHead(width, width, 2, 2)
        self.bbox_embed = RegressionHead(width, width, 4, 3)

    def forward(self, memory, positions, mask, boxes):
        width = memory.shape[-1]
        state = memory.new_zeros((*boxes.shape[:2], width))
        for index, layer in enumerate(self.layers):
            embedding = anchor_embedding(boxes, width)
            queries = self.ref_point_head(embedding)
            scale = self.query_scale(state) if index else 1
            ratio = self.ref_anchor_head(state).sigmoid() / boxes[..., 2:]
            sine = (embedding[..., :width] * scale).unflatten(-1, (2, -1))
            signal = (sine * ratio.flip(-1).unsqueeze(-1)).flatten(-2)
            state = layer(state, queries, memory, positions, signal, mask)
            reference = torch.logit(boxes, eps=1e-5)
            boxes = (reference + self.bbox_embed(state)).sigmoid()
        state = self.layernorm(state)
        return state, (reference + self.bbox_embed(state)).sigmoid()


class DabDetrModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.backbone = DetrBackbone(config.backbone, track_shortcuts=False)
        self.input_projection = nn.Conv2d(self.backbone.output_channels, config.hidden_size, 1)
        self.encoder = DabDetrEncoder(config)
        self.query_refpoint_embeddings = nn.Embedding(config.num_queries, 4)
        self.decoder = DabDetrDecoder(config)
        self.temperature = config.temperature_width

    def forward(self, pixels, pixel_mask):
        features = self.input_projection(self.backbone(pixels))
        batch = features.shape[0]
        positions, mask = spatial_inputs(features, pixel_mask, self.temperature)
        memory = self.encoder(features.flatten(2).transpose(1, 2), positions, mask)
        boxes = self.query_refpoint_embeddings.weight.sigmoid().expand(batch, -1, -1)
        return self.decoder(memory, positions, mask, boxes)


class DabDetrForObjectDetection(DetrForObjectDetection):
    config_class = DabDetrConfig
    attn_features = DetrForObjectDetection.attn_features - {FEATURE.ATTN_SDPA}

    def __init__(self, config):
        TypedModelBase.__init__(self, config)
        self.model = DabDetrModel(config)
        self.class_labels_classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def predict(self, state, boxes):
        return DetrOutput(logits=self.class_labels_classifier(state), pred_boxes=boxes, last_hidden_state=state)
