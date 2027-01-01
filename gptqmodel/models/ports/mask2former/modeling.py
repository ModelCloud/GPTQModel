# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..d_fine.encoder import DFineFeedForward
from ..detr.modeling import DetrAttn, spatial_positions
from ..grounding_dino.modeling import _VisionEnhancer
from ..maskformer.modeling import Lateral, MaskFormerOutput, SwinMaskBackbone
from ..runtime import ModelOutput, can_return_tuple
from .checkpoint import normalize_checkpoint_state
from .configuration import Mask2FormerConfig


def _positions(x):
    b, c, h, w = x.shape
    valid = torch.ones((b, h, w), device=x.device, dtype=torch.bool)
    return spatial_positions(valid, c).to(x.dtype)


class PixelPyramid(nn.Module):
    def __init__(self, c):
        super().__init__()
        width = c.hidden_size
        base = c.backbone_config.embed_dim
        self.input_projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(base << i, width, 1), nn.GroupNorm(32, width)) for i in (3, 2, 1)
        )
        self.level_embed = nn.Parameter(torch.zeros(3, width))
        self.layers = nn.ModuleList(_VisionEnhancer(c) for _ in range(c.encoder_layers))
        self.lateral = Lateral(base, width)
        self.mask_projection = nn.Conv2d(width, c.mask_feature_size, 1)

    def forward(self, features):
        tokens = []
        positions = []
        centers = []
        shapes = []
        for i, proj in enumerate(self.input_projections):
            x = proj(features[-1 - i])
            h, w = x.shape[-2:]
            shapes.append((h, w))
            tokens.append(x.flatten(2).transpose(1, 2))
            positions.append(_positions(x) + self.level_embed[i])
            rows, cols = torch.meshgrid(
                torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"
            )
            centers.append(torch.stack(((cols + 0.5) / w, (rows + 0.5) / h), -1).flatten(0, 1))
        memory = torch.cat(tokens, 1)
        pos = torch.cat(positions, 1)
        anchors = torch.cat(centers)[None, :, None].to(memory.dtype)
        valid = torch.ones(memory.shape[:2], device=memory.device, dtype=torch.bool)
        for layer in self.layers:
            memory = layer(memory, pos, valid, anchors, shapes)
        streams = memory.transpose(1, 2).split([h * w for h, w in shapes], 2)
        levels = [s.unflatten(2, shape) for s, shape in zip(streams, shapes, strict=True)]
        return levels, self.mask_projection(self.lateral(levels[-1], features[0], mode="bilinear"))


class MaskedLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        width = c.hidden_size
        self.cross_attn = nn.MultiheadAttention(width, c.attn_heads, batch_first=True)
        self.cross_attn_layer_norm = nn.LayerNorm(width)
        self.self_attn = DetrAttn(c, width, c.attn_heads, c.dropout)
        self.input_layernorm = nn.LayerNorm(width)
        self.mlp = DFineFeedForward(width, c.intermediate_size, c.activation_function)
        self.pre_mlp_layernorm = nn.LayerNorm(width)

    def forward(self, state, queries, memory, positions, mask):
        delta, _ = self.cross_attn(state + queries, memory + positions, memory, attn_mask=mask, need_weights=True)
        x = self.cross_attn_layer_norm(state + delta)
        shifted = x + queries
        x = self.input_layernorm(x + self.self_attn(shifted, shifted, x))
        return self.pre_mlp_layernorm(x + self.mlp(x))


@dataclass
class Mask2FormerFeatures(ModelOutput):
    encoder_last_hidden_state: torch.Tensor | None = None
    pixel_decoder_last_hidden_state: torch.Tensor | None = None
    transformer_decoder_last_hidden_state: torch.Tensor | None = None
    masks_queries_logits: tuple[torch.Tensor, ...] | None = None


class Mask2FormerModel(SwinMaskBackbone):
    with_classifier = False
    config_class = Mask2FormerConfig
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config, config.hidden_size)
        self.pyramid = PixelPyramid(config)
        self.level_embed = nn.Embedding(3, config.hidden_size)
        self.queries_features = nn.Embedding(config.num_queries, config.hidden_size)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(MaskedLayer(config) for _ in range(config.decoder_layers - 1))
        self.decoder.layernorm = nn.LayerNorm(config.hidden_size)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, pixel_mask=None, **kwargs):
        features = self.encode_pixels(pixel_values)
        levels, pixels = self.pyramid(features)
        memory = [x.flatten(2).transpose(1, 2) + self.level_embed.weight[i] for i, x in enumerate(levels)]
        positions = [_positions(x) for x in levels]
        queries = self.queries_embedder.weight.expand(pixel_values.shape[0], -1, -1)
        state = self.queries_features.weight.expand_as(queries)
        predictions = []
        for i, layer in enumerate(self.decoder.layers):
            j = i % 3
            masks = torch.einsum("bqc,bchw->bqhw", self.mask_embedder(self.decoder.layernorm(state)), pixels)
            if not self.with_classifier:
                predictions.append(masks)
            blocked = (
                F.interpolate(masks, size=levels[j].shape[-2:], mode="bilinear", align_corners=False).flatten(2) < 0
            )
            # Empty predicted regions fall back to the entire feature map.
            blocked = blocked & ~blocked.all(-1, keepdim=True)
            state = layer(
                state, queries, memory[j], positions[j], blocked.repeat_interleave(self.config.attn_heads, 0)
            )
        raw = state
        state = self.decoder.layernorm(state)
        masks = torch.einsum("bqc,bchw->bqhw", self.mask_embedder(state), pixels)
        if not self.with_classifier:
            return Mask2FormerFeatures(features[-1], pixels, raw, (*predictions, masks))
        return MaskFormerOutput(self.class_predictor(state), masks, features[-1], pixels, raw)


class Mask2FormerForUniversalSegmentation(Mask2FormerModel):
    with_classifier = True
