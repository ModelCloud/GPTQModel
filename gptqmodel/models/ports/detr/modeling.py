# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ResNet DETR with mask-aware spatial positions and learned object queries."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.attention import encoder_eager_attn

from ..d_fine.decoder import RegressionHead
from ..d_fine.encoder import DFineFeedForward, DFineSelfAttn, FrozenBatchNorm
from ..d_fine.modeling import DFineDetectionOutput
from ..model_entry import TypedModelBase
from ..runtime import ALL_ATTN_FUNCTIONS, can_return_tuple
from .configuration import DetrConfig, TableTransformerConfig


class DetrBackbone(nn.Module):
    def __init__(self, backbone, *, track_shortcuts=True):
        super().__init__()
        from torchvision.models.resnet import BasicBlock, Bottleneck

        block, depths = (BasicBlock, (2, 2, 2, 2)) if backbone == "resnet18" else (Bottleneck, (3, 4, 6, 3))

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = FrozenBatchNorm(64)
        width = 64
        for i, count in enumerate(depths):
            inner = 64 << i
            stride = 2 if i else 1
            output = block.expansion * inner
            shortcut = None
            if width != output:
                shortcut = nn.Sequential(
                    nn.Conv2d(width, output, 1, stride=stride, bias=False), FrozenBatchNorm(output)
                )
                if track_shortcuts:
                    shortcut[1].register_buffer("num_batches_tracked", torch.tensor(0))
            blocks = [block(width, inner, stride, shortcut, norm_layer=FrozenBatchNorm)]
            width = output
            blocks.extend(block(width, inner, norm_layer=FrozenBatchNorm) for _ in range(count - 1))
            self.add_module(f"layer{i + 1}", nn.Sequential(*blocks))
        self.output_channels = width

    def pyramid(self, pixels):
        stem = F.max_pool2d(self.bn1(self.conv1(pixels)).relu(), 3, 2, 1)
        base = self.layer1(stem)
        first = self.layer2(base)
        second = self.layer3(first)
        return base, first, second, self.layer4(second)

    def feature_maps(self, pixels):
        return self.pyramid(pixels)[1:]

    def forward(self, pixels):
        return self.feature_maps(pixels)[-1]


class DetrAttn(DFineSelfAttn):
    eager_attn_forward = staticmethod(encoder_eager_attn)

    def forward(self, query, key, value, mask=None):
        def split(x):
            return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        attend = ALL_ATTN_FUNCTIONS.get_interface(self.config._attn_implementation, self.eager_attn_forward)
        q = split(self.q(query))
        scaling = self.head_dim**-0.5
        if self.config.scale_queries:
            q = q * scaling
            scaling = 1.0
        output, _ = attend(
            self,
            q,
            split(self.k(key)),
            split(self.v(value)),
            attention_mask=mask,
            scaling=scaling,
            dropout=self.attention_dropout if self.training else 0.0,
        )
        return self.out(output.flatten(-2))


class DetrLayer(nn.Module):
    attn_cls = DetrAttn

    def __init__(self, config, decoder):
        super().__init__()
        width = config.hidden_size
        heads = config.decoder_attention_heads if decoder else config.attn_heads
        self.self_attn = self.attn_cls(config, width, heads, config.attention_dropout)
        self.input_layernorm = nn.LayerNorm(width)
        if decoder:
            self.cross_attn = self.attn_cls(config, width, heads, config.attention_dropout)
            self.cross_attn_layer_norm = nn.LayerNorm(width)
        self.mlp = DFineFeedForward(
            width, config.decoder_ffn_dim if decoder else config.intermediate_size, config.activation_function
        )
        self.pre_mlp_layernorm = nn.LayerNorm(width)

    def forward(self, hidden_states, *, position_embeddings, attention_mask=None, memory=None, spatial=None, **kwargs):
        shifted = hidden_states + position_embeddings
        value = self.self_attn(shifted, shifted, hidden_states, attention_mask if memory is None else None)
        state = self.input_layernorm(hidden_states + value)
        if memory is not None:
            cross = self.cross_attn(state + position_embeddings, memory + spatial, memory, attention_mask)
            state = self.cross_attn_layer_norm(state + cross)
        return self.pre_mlp_layernorm(state + self.mlp(state))


class TableTransformerLayer(DetrLayer):
    """Normalize each residual branch input before applying spatial or query positions."""

    def forward(self, hidden_states, *, position_embeddings, attention_mask=None, memory=None, spatial=None, **kwargs):
        normalized = self.input_layernorm(hidden_states)
        shifted = normalized + position_embeddings
        state = hidden_states + self.self_attn(
            shifted, shifted, normalized, attention_mask if memory is None else None
        )
        if memory is not None:
            query = self.cross_attn_layer_norm(state) + position_embeddings
            state = state + self.cross_attn(query, memory + spatial, memory, attention_mask)
        return state + self.mlp(self.pre_mlp_layernorm(state))


class DetrStack(nn.Module):
    def __init__(self, config, decoder=False):
        super().__init__()
        count = config.decoder_layers if decoder else config.layers_hidden
        pre_norm = isinstance(config, TableTransformerConfig)
        layer = TableTransformerLayer if pre_norm else DetrLayer
        self.layers = nn.ModuleList(layer(config, decoder) for _ in range(count))
        self.layernorm = nn.LayerNorm(config.hidden_size) if decoder or pre_norm else nn.Identity()

    def forward(self, state, **kwargs):
        for layer in self.layers:
            state = layer(state, **kwargs)
        return self.layernorm(state)


def spatial_positions(mask, width, temperature=10000, *, offset=0.0):
    freq = temperature ** (torch.arange(width // 4, device=mask.device, dtype=torch.float32) / (width // 4))
    axes = []
    for axis in (1, 2):
        distance = mask.cumsum(axis, dtype=torch.float32)
        phase = (distance + offset) / (distance.narrow(axis, -1, 1) + 1e-6) * math.tau
        angles = phase.unsqueeze(-1) / freq
        axes.append(torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2))
    return torch.cat(axes, -1).flatten(1, 2)


def spatial_inputs(features, pixel_mask, temperature=10000):
    batch, width, h, w = features.shape
    valid = (
        torch.ones((batch, h, w), device=features.device, dtype=torch.bool)
        if pixel_mask is None
        else F.interpolate(pixel_mask[:, None].float(), (h, w))[:, 0].bool()
    )
    positions = spatial_positions(valid, width, temperature).to(features.dtype)
    mask = (
        torch.zeros_like(valid, dtype=features.dtype)
        .masked_fill(~valid, torch.finfo(features.dtype).min)
        .flatten(1)[:, None, None, :]
    )
    return positions, mask


class DetrModel(nn.Module):
    @staticmethod
    def build_decoder(config):
        return DetrStack(config, decoder=True)

    def __init__(self, config):
        super().__init__()
        self.backbone = DetrBackbone(config.backbone)
        self.input_projection = nn.Conv2d(self.backbone.output_channels, config.hidden_size, 1)
        self.query_position_embeddings = nn.Embedding(config.num_queries, config.hidden_size)
        self.encoder = DetrStack(config)
        self.decoder = self.build_decoder(config)

    def forward(self, pixels, pixel_mask):
        features = self.input_projection(self.backbone(pixels))
        return self.decode_features(features, pixel_mask)[:2]

    def decode_features(self, features, pixel_mask):
        batch = features.shape[0]
        positions, mask = spatial_inputs(features, pixel_mask)
        memory = self.encoder(features.flatten(2).transpose(1, 2), position_embeddings=positions, attention_mask=mask)
        queries = self.query_position_embeddings.weight.expand(batch, -1, -1)
        result = self.decoder(
            torch.zeros_like(queries),
            position_embeddings=queries,
            attention_mask=mask,
            memory=memory,
            spatial=positions,
        )
        return result, memory, mask


@dataclass
class DetrOutput(DFineDetectionOutput):
    encoder_last_hidden_state: torch.Tensor | None = None


class DetrForObjectDetection(TypedModelBase):
    model_class = DetrModel
    background_classes = 1
    config_class = DetrConfig
    main_input_name = "pixel_values"
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.model = self.model_class(config)
        self.build_heads(config)
        self.post_init()

    def build_heads(self, config):
        self.class_labels_classifier = nn.Linear(config.hidden_size, config.num_labels + self.background_classes)
        self.bbox_predictor = RegressionHead(config.hidden_size, config.hidden_size, 4, 3)

    @can_return_tuple
    def forward(self, pixel_values, pixel_mask=None, labels=None, **kwargs):
        if labels is not None or pixel_values.ndim != 4 or not pixel_values.numel() or pixel_values.shape[1] != 3:
            raise ValueError("DETR inference requires nonempty RGB batches")
        if pixel_mask is not None and pixel_mask.shape != pixel_values[:, 0].shape:
            raise ValueError("Expected a BHW pixel mask")
        return self.predict(*self.model(pixel_values, pixel_mask))

    def predict(self, state, memory):
        return DetrOutput(
            logits=self.class_labels_classifier(state),
            pred_boxes=self.bbox_predictor(state).sigmoid(),
            last_hidden_state=state,
            encoder_last_hidden_state=memory,
        )


class TableTransformerForObjectDetection(DetrForObjectDetection):
    config_class = TableTransformerConfig
