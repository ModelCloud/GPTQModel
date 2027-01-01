# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Four-resolution point sampling for the single-stage Deformable DETR detector."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA

from ..conditional_detr.modeling import ConditionalDetrForObjectDetection
from ..d_fine.encoder import DFineFeedForward, DFineSelfAttn
from ..detr.modeling import DetrBackbone, spatial_positions
from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple
from ..runtime.deformable import DeformableAttn, feature_centers, valid_sizes
from .configuration import DeformableDetrConfig


class DeformableDetrLayer(nn.Module):
    def __init__(self, config, decoder):
        super().__init__()
        width = config.hidden_size
        self.input_layernorm = nn.LayerNorm(width)
        if decoder:
            self.self_attn = DFineSelfAttn(config, width, config.decoder_attention_heads, config.attention_dropout)
            self.cross_attn = DeformableAttn(config, config.decoder_cross_attention_heads, config.decoder_sampling_points)
            self.cross_attn_layer_norm = nn.LayerNorm(width)
        else:
            self.self_attn = DeformableAttn(config, config.attn_heads, config.encoder_sampling_points)
            self.cross_attn = None
        self.mlp = DFineFeedForward(
            width, config.decoder_ffn_dim if decoder else config.intermediate_size, config.activation_function
        )
        self.pre_mlp_layernorm = nn.LayerNorm(width)

    def forward(self, hidden_states, *, position_embeddings, visible, anchors, shapes, memory=None, **kwargs):
        if self.cross_attn is None:
            update = self.self_attn(hidden_states + position_embeddings, hidden_states, visible, anchors, shapes)
            state = self.input_layernorm(hidden_states + update)
        else:
            update = self.self_attn(hidden_states, position_embeddings)
            state = self.input_layernorm(hidden_states + update)
            cross = self.cross_attn(state + position_embeddings, memory, visible, anchors, shapes)
            state = self.cross_attn_layer_norm(state + cross)
        return self.pre_mlp_layernorm(state + self.mlp(state))


class DeformableDetrStack(nn.Module):
    def __init__(self, config, decoder=False):
        super().__init__()
        count = config.decoder_layers if decoder else config.layers_hidden
        self.layers = nn.ModuleList(DeformableDetrLayer(config, decoder) for _ in range(count))

    def forward(self, state, *, history=None, **kwargs):
        for layer in self.layers:
            state = layer(state, **kwargs)
            if history is not None:
                history.append(state)
        return state


@dataclass
class DeformableDetrFeatures(ModelOutput):
    init_reference_points: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    intermediate_hidden_states: torch.Tensor | None = None
    intermediate_reference_points: torch.Tensor | None = None
    encoder_last_hidden_state: torch.Tensor | None = None


class DeformableDetrModel(TypedModelBase):
    config_class = DeformableDetrConfig
    main_input_name = "pixel_values"
    attn_features = SDPA

    def __init__(self, config, *, detection=False):
        super().__init__(config)
        width = config.hidden_size
        self.backbone = DetrBackbone(config.backbone)
        self.input_projection = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, width, 1), nn.GroupNorm(32, width)) for channels in (512, 1024, 2048)
        )
        self.input_projection.append(nn.Sequential(nn.Conv2d(2048, width, 3, 2, 1), nn.GroupNorm(32, width)))
        if detection:
            self.level_embedding = nn.Parameter(torch.zeros(config.feature_levels, width))
        else:
            # A module owner lets lazy calibration load this tensor with the pyramid.
            self.level_embedding = nn.Embedding(config.feature_levels, width)
        self.encoder = DeformableDetrStack(config)
        self.query_position_embeddings = nn.Embedding(config.num_queries, width * 2)
        self.reference_points = nn.Linear(width, 2)
        self.decoder = DeformableDetrStack(config, decoder=True)

        self.post_init()

    def get_input_embeddings(self):
        # Both learned tables describe spatial features, not token inputs.
        return None

    @can_return_tuple
    def forward(self, pixel_values, pixel_mask=None, **kwargs):
        if pixel_values.ndim != 4 or not pixel_values.numel() or pixel_values.shape[1] != 3:
            raise ValueError("Deformable DETR requires nonempty RGB batches")
        if pixel_mask is not None and pixel_mask.shape != pixel_values[:, 0].shape:
            raise ValueError("Expected a BHW pixel mask")
        return self._features(pixel_values, pixel_mask)

    def _features(self, pixels, pixel_mask, detection=False):
        if pixel_mask is None:
            pixel_mask = torch.ones_like(pixels[:, 0], dtype=torch.bool)
        levels = self.level_embedding if detection else self.level_embedding.weight
        maps = self.backbone.feature_maps(pixels)
        features, positions, masks, centers, ratios, shapes = [], [], [], [], [], []
        for index, (projection, source) in enumerate(zip(self.input_projection, (*maps, maps[-1]), strict=True)):
            feature = projection(source)
            height, width = feature.shape[-2:]
            valid = F.interpolate(pixel_mask[:, None].float(), size=(height, width))[:, 0].bool()
            extent = valid_sizes(valid)
            ratios.append(extent / extent.new_tensor((width, height)))
            centers.append(feature_centers((height, width), feature) / extent[:, None].clamp_min(1))
            positions.append(spatial_positions(valid, feature.shape[1], offset=-0.5).to(feature) + levels[index].to(feature))
            masks.append(valid.flatten(1))
            shapes.append((height, width))
            features.append(feature.flatten(2).transpose(1, 2))
        scale = torch.stack(ratios, dim=1)[:, None]
        visible = torch.cat(masks, dim=1)
        memory = self.encoder(
            torch.cat(features, dim=1), position_embeddings=torch.cat(positions, dim=1),
            visible=visible, anchors=torch.cat(centers, dim=1)[:, :, None] * scale, shapes=shapes,
        )
        queries, content = self.query_position_embeddings.weight.expand(pixels.shape[0], -1, -1).chunk(2, dim=-1)
        reference = self.reference_points(queries)
        history = None if detection else []
        state = self.decoder(
            content, position_embeddings=queries, visible=visible, anchors=reference.sigmoid()[:, :, None] * scale,
            shapes=shapes, memory=memory, history=history,
        )
        if detection:
            return (state, reference), memory
        points = reference.sigmoid()
        return DeformableDetrFeatures(
            init_reference_points=points,
            last_hidden_state=state,
            intermediate_hidden_states=torch.stack(history, dim=1),
            intermediate_reference_points=points[:, None].expand(-1, len(history), -1, -1),
            encoder_last_hidden_state=memory,
        )


class _DetectionFeatures(DeformableDetrModel):
    def __init__(self, config):
        super().__init__(config, detection=True)

    def forward(self, pixels, pixel_mask):
        return self._features(pixels, pixel_mask, detection=True)


class DeformableDetrForObjectDetection(ConditionalDetrForObjectDetection):
    config_class = DeformableDetrConfig
    model_class = _DetectionFeatures
