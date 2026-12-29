# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Grounding DINO's bidirectional text and image detector."""

from dataclasses import dataclass
from math import pi, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN

from ..donut.modeling import DonutVisionEncoder
from ..internvl_chat.modeling_intern_vit import DropPath
from ..model_entry import TypedModelBase
from ..native.roberta.modeling_roberta import RobertaEmbeddings, RobertaEncoder
from ..runtime import ModelOutput, can_return_tuple
from ..runtime import initialization as init
from .configuration import GroundingDinoConfig, GroundingDinoVisionConfig


@dataclass
class GroundingDinoOutput(ModelOutput):
    logits: torch.Tensor | None = None
    pred_boxes: torch.Tensor | None = None
    input_ids: torch.Tensor | None = None


def phrase_inputs(input_ids, token_type_ids, limit):
    if input_ids.ndim != 2 or not input_ids.numel():
        raise ValueError("Grounding DINO requires nonempty input_ids with shape [batch, text]")
    if token_type_ids is not None and token_type_ids.shape != input_ids.shape:
        raise ValueError("Grounding DINO token_type_ids must match input_ids")
    length = input_ids.size(1)
    positions = torch.arange(length, device=input_ids.device)
    delimiters = torch.isin(input_ids, input_ids.new_tensor([101, 102, 1012, 1029]))
    previous = F.pad(torch.where(delimiters, positions, -1).cummax(1).values[:, :-1], (1, 0), value=-1)
    closing = torch.where(delimiters, positions, length).flip((1,)).cummin(1).values.flip((1,))
    in_phrase = (closing > 0) & (closing < length - 1)
    closing, in_phrase = closing[:, :limit], in_phrase[:, :limit]
    positions = positions[:limit]
    same_phrase = (closing[:, :, None] == closing[:, None, :]) & in_phrase[:, None, :]
    diagonal = positions[:, None] == positions[None, :]
    ids = torch.where(in_phrase, positions - previous[:, :limit] - 1, 0)
    types = None if token_type_ids is None else token_type_ids[:, :limit]
    return input_ids[:, :limit], types, (same_phrase | diagonal)[:, None], ids


def _sinusoid(coordinates, width, temperature=10_000):
    bands = torch.arange(width, dtype=torch.float32, device=coordinates.device)
    angles = coordinates[..., None] / (temperature ** (2 * bands.div(2, rounding_mode="floor") / width))
    return torch.stack((angles[..., ::2].sin(), angles[..., 1::2].cos()), dim=-1).flatten(-2)


def _image_positions(mask, width, temperature):
    rows = mask.cumsum(1, dtype=torch.float32)
    columns = mask.cumsum(2, dtype=torch.float32)
    rows = rows / (rows[:, -1:, :] + 1e-6) * (2 * pi)
    columns = columns / (columns[:, :, -1:] + 1e-6) * (2 * pi)
    return _sinusoid(torch.stack((rows, columns), dim=-1), width // 2, temperature).flatten(-2).flatten(1, 2)


def _feature_centers(shape, like):
    height, width = shape
    row, col = torch.meshgrid(
        torch.arange(height, dtype=like.dtype, device=like.device),
        torch.arange(width, dtype=like.dtype, device=like.device),
        indexing="ij",
    )
    return torch.stack((col, row), dim=-1).flatten(0, 1) + 0.5


def _valid_sizes(mask):
    return torch.stack((mask[:, 0].sum(1), mask[:, :, 0].sum(1)), dim=-1)


def _sample_levels(value, grids, weights, shapes):
    batch, _, heads, channels = value.shape
    query_count, points = grids.size(1), grids.size(-2)
    sampled = []
    for level, (part, (height, width)) in enumerate(zip(
        value.split(tuple(h * w for h, w in shapes), dim=1), shapes, strict=True,
    )):
        maps = part.permute(0, 2, 3, 1).reshape(batch * heads, channels, height, width)
        locations = grids[:, :, :, level].transpose(1, 2).reshape(batch * heads, query_count, points, 2)
        locations = 2 * locations - 1
        # CPU grid sampling requires single precision for half and bfloat16 feature maps.
        if maps.device.type == "cpu" and maps.dtype in (torch.float16, torch.bfloat16):
            maps = maps.float()
        samples = F.grid_sample(maps, locations.to(maps.dtype), align_corners=False)
        sampled.append(samples.to(value.dtype))
    weighted = torch.stack(sampled, dim=-2).flatten(-2)
    weights = weights.transpose(1, 2).reshape(batch * heads, 1, query_count, -1)
    return (weighted * weights).sum(-1).reshape(batch, heads * channels, query_count).transpose(1, 2).contiguous()


class GroundingDinoSwin(DonutVisionEncoder):
    config_class = GroundingDinoVisionConfig

    def __init__(self, config):
        super().__init__(config)
        self.stage_norms = nn.ModuleDict({
            f"stage{index}": nn.LayerNorm(config.embed_dim << (index - 1), eps=config.layer_norm_eps)
            for index in config.out_indices
        })
        self.post_init()

    def forward(self, pixels):
        hidden, height, width = self.patch_embedding(pixels)
        features = []
        for index, stage in enumerate(self.stages, start=1):
            hidden, _ = stage.encode(hidden, height, width, always_partition=True)
            name = f"stage{index}"
            if name in self.stage_norms:
                stage_output = self.stage_norms[name](hidden)
                features.append(stage_output.transpose(1, 2).unflatten(-1, (height, width)))
            if stage.downsample is not None:
                hidden, height, width = stage.downsample(hidden, height, width)
        return features


class GroundingDinoBert(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = RobertaEmbeddings(config)
        self.embeddings.position_embeddings.padding_idx = None
        self.encoder = RobertaEncoder(config)

    def forward(self, input_ids, token_type_ids, phrase_mask, position_ids):
        embeddings = self.embeddings(input_ids, token_type_ids, position_ids)
        bias = embeddings.new_zeros(phrase_mask.shape).masked_fill(~phrase_mask, torch.finfo(embeddings.dtype).min)
        return self.encoder(embeddings, attention_mask=bias).last_hidden_state


class _Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.depth = width // heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def _heads(self, projections):
        return projections.unflatten(-1, (self.heads, self.depth)).transpose(1, 2)

    def forward(self, queries, keys, values, allowed=None):
        query, key, value = self._heads(self.q(queries)), self._heads(self.k(keys)), self._heads(self.v(values))
        logits = (query @ key.transpose(-1, -2)) / sqrt(self.depth)
        if allowed is not None:
            logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
        output = self.dropout(logits.softmax(-1)) @ value
        return self.out(output.transpose(1, 2).flatten(-2))


class _DeformableAttention(nn.Module):
    def __init__(self, config, heads, points):
        super().__init__()
        width = config.hidden_size
        self.heads = heads
        self.depth = width // heads
        self.levels = config.feature_levels
        self.points = points
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.offset_projection = nn.Linear(width, heads * self.levels * points * 2)
        self.weight_projection = nn.Linear(width, heads * self.levels * points)

    def forward(self, queries, memory, visible, anchors, shapes):
        values = self.v(memory).masked_fill(~visible[..., None], 0).unflatten(-1, (self.heads, self.depth))
        offsets = self.offset_projection(queries).unflatten(-1, (self.heads, self.levels, self.points, 2))
        weights = self.weight_projection(queries).unflatten(-1, (self.heads, self.levels * self.points))
        weights = weights.softmax(-1).unflatten(-1, (self.levels, self.points))
        if anchors.size(-1) == 4:
            grids = anchors[:, :, None, :, None, :2] + (
                offsets / self.points * anchors[:, :, None, :, None, 2:] * 0.5
            )
        else:
            scale = offsets.new_tensor([(width, height) for height, width in shapes])
            grids = anchors[:, :, None, :, None] + offsets / scale[None, None, None, :, None]
        return self.out(_sample_levels(values, grids, weights, shapes))


class _FeedForward(nn.Module):
    def __init__(self, width, intermediate, activation, dropout):
        super().__init__()
        self.up = nn.Linear(width, intermediate)
        self.down = nn.Linear(intermediate, width)
        self.activation = ACT2FN[activation]
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden):
        return self.down(self.dropout(self.activation(self.up(hidden))))


class _BoxMLP(nn.Module):
    def __init__(self, width, source, output, *, depth):
        super().__init__()
        dimensions = (source,) + (width,) * (depth - 1) + (output,)
        self.layers = nn.ModuleList(nn.Linear(src, dst) for src, dst in zip(dimensions[:-1], dimensions[1:], strict=True))

    def forward(self, inputs):
        for layer in self.layers[:-1]:
            inputs = layer(inputs).relu()
        return self.layers[-1](inputs)


class _BidirectionalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, intermediate = config.hidden_size, config.encoder_intermediate_size // 2
        self.heads = config.encoder_attention_heads // 2
        self.depth = intermediate // self.heads
        self.scale = self.depth ** -0.5
        self.q_vision = nn.Linear(width, intermediate)
        self.k_text = nn.Linear(width, intermediate)
        self.v_vision = nn.Linear(width, intermediate)
        self.v_text = nn.Linear(width, intermediate)
        self.out_vision = nn.Linear(intermediate, width)
        self.out_text = nn.Linear(intermediate, width)
        self.dropout = nn.Dropout(config.fusion_dropout)

    def _heads(self, projections):
        return projections.unflatten(-1, (self.heads, self.depth)).transpose(1, 2)

    def _mix(self, logits, values, visible):
        weights = logits.masked_fill(~visible[:, None, None, :], -torch.inf).softmax(-1)
        return (self.dropout(weights) @ self._heads(values)).transpose(1, 2).flatten(-2)

    def forward(self, vision, text, vision_mask, text_mask):
        query = self._heads(self.q_vision(vision) * self.scale)
        key = self._heads(self.k_text(text))
        joint = query @ key.transpose(-1, -2)
        vision_logits = (joint - joint.amax()).clamp(-50_000, 50_000)
        text_logits = vision_logits.transpose(-1, -2)
        text_logits = (text_logits - text_logits.amax(-1, keepdim=True)).clamp(-50_000, 50_000)
        mixed_vision = self._mix(vision_logits, self.v_text(text), text_mask)
        mixed_text = self._mix(text_logits, self.v_vision(vision), vision_mask)
        return self.out_vision(mixed_vision), self.out_text(mixed_text)


class _Fusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.vision_input_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.text_input_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.cross_attn = _BidirectionalAttention(config)
        self.vision_scale = nn.Parameter(torch.full((width,), 1e-4))
        self.text_scale = nn.Parameter(torch.full((width,), 1e-4))
        self.drop_path = DropPath(config.fusion_droppath)

    def forward(self, vision, text, vision_mask, text_mask):
        vision = self.vision_input_layernorm(vision)
        text = self.text_input_layernorm(text)
        image_delta, text_delta = self.cross_attn(vision, text, vision_mask, text_mask)
        return vision + self.drop_path(self.vision_scale * image_delta), text + self.drop_path(self.text_scale * text_delta)


class _TextEnhancer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.self_attn = _Attention(width, config.encoder_attention_heads // 2, config.text_enhancer_dropout)
        self.post_self_attn_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.post_feedforward_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = _FeedForward(width, config.encoder_intermediate_size // 2, config.activation_function, config.text_enhancer_dropout)
        self.dropout = nn.Dropout(config.text_enhancer_dropout)

    def forward(self, hidden, position, phrase_mask):
        positioned = hidden + position
        hidden = self.post_self_attn_layernorm(hidden + self.dropout(self.self_attn(positioned, positioned, hidden, phrase_mask)))
        return self.post_feedforward_layernorm(hidden + self.dropout(self.mlp(hidden)))


class _VisionEnhancer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.self_attn = _DeformableAttention(config, config.encoder_attention_heads, config.encoder_sampling_points)
        self.post_self_attn_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.post_feedforward_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = _FeedForward(width, config.encoder_intermediate_size, config.activation_function, config.activation_dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, position, visible, anchors, shapes):
        delta = self.self_attn(hidden + position, hidden, visible, anchors, shapes)
        hidden = self.post_self_attn_layernorm(hidden + self.dropout(delta))
        return self.post_feedforward_layernorm(hidden + self.dropout(self.mlp(hidden)))


class _EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fusion_layer = _Fusion(config)
        self.text_enhancer_layer = _TextEnhancer(config)
        self.deformable_layer = _VisionEnhancer(config)

    def forward(self, vision, text, vision_mask, text_mask, image_pos, text_pos, phrase_mask, anchors, shapes):
        vision, text = self.fusion_layer(vision, text, vision_mask, text_mask)
        text = self.text_enhancer_layer(text, text_pos, phrase_mask)
        vision = self.deformable_layer(vision, image_pos, vision_mask, anchors, shapes)
        return vision, text


class _Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(_EncoderLayer(config) for _ in range(config.encoder_layers_hidden))

    def forward(self, vision, text, vision_mask, text_mask, image_pos, text_pos, phrase_mask, centers, ratios, shapes):
        anchors = centers[:, :, None] * ratios[:, None]
        for layer in self.layers:
            vision, text = layer(vision, text, vision_mask, text_mask, image_pos, text_pos, phrase_mask, anchors, shapes)
        return vision, text


class _DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads = config.hidden_size, config.decoder_attention_heads
        self.self_attn = _Attention(width, heads, config.attention_dropout)
        self.cross_attn_text = _Attention(width, heads, config.attention_dropout)
        self.cross_attn_vision = _DeformableAttention(config, heads, config.decoder_sampling_points)
        self.post_self_attn_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.post_cross_attn_text_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.post_cross_attn_vision_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.post_feedforward_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = _FeedForward(width, config.decoder_intermediate_size, config.activation_function, config.activation_dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, position, vision, text, vision_mask, text_mask, anchors, shapes):
        positioned = hidden + position
        hidden = self.post_self_attn_layernorm(hidden + self.dropout(self.self_attn(positioned, positioned, hidden)))
        text_delta = self.cross_attn_text(hidden + position, text, text, text_mask[:, None, None, :])
        hidden = self.post_cross_attn_text_layernorm(hidden + self.dropout(text_delta))
        vision_delta = self.cross_attn_vision(hidden + position, vision, vision_mask, anchors, shapes)
        hidden = self.post_cross_attn_vision_layernorm(hidden + self.dropout(vision_delta))
        return self.post_feedforward_layernorm(hidden + self.dropout(self.mlp(hidden)))


class _Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.width = config.hidden_size
        self.layers = nn.ModuleList(_DecoderLayer(config) for _ in range(config.decoder_layers_hidden))
        self.output_layernorm = nn.LayerNorm(self.width, eps=config.layer_norm_eps)
        self.query_position_mlp = _BoxMLP(self.width, 2 * self.width, self.width, depth=2)

    def forward(self, hidden, boxes, vision, text, vision_mask, text_mask, ratios, shapes, box_head):
        scales = torch.cat((ratios, ratios), dim=-1)[:, None]
        for index, layer in enumerate(self.layers):
            anchors = boxes[:, :, None] * scales
            x, y, w, h = anchors[:, :, 0].unbind(-1)
            coords = torch.stack((y, x, w, h), dim=-1) * (2 * pi)
            embedding = _sinusoid(coords, self.width // 2).flatten(-2).to(hidden.dtype)
            position = self.query_position_mlp(embedding)
            hidden = layer(hidden, position, vision, text, vision_mask, text_mask, anchors, shapes)
            prior = torch.special.logit(boxes, eps=1e-5)
            if index + 1 < len(self.layers):
                boxes = (prior + box_head(hidden)).sigmoid().detach()
        hidden = self.output_layernorm(hidden)
        return hidden, (prior + box_head(hidden)).sigmoid()


def _contrastive_scores(vision, text, visible, limit):
    logits = (vision @ text.transpose(-1, -2)).masked_fill(~visible[:, None], -torch.inf)
    return F.pad(logits, (0, limit - logits.size(-1)), value=-torch.inf)


class _Detector(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.width = width
        self.config = config
        self.vision_backbone = GroundingDinoSwin(config.backbone_config)
        self.text_backbone = GroundingDinoBert(config.text_config)
        self.text_projection = nn.Linear(config.text_config.hidden_size, width)
        channels = [config.backbone_config.embed_dim << (index - 1) for index in config.backbone_config.out_indices]
        projections = [
            nn.Sequential(nn.Conv2d(channel, width, 1), nn.GroupNorm(32, width)) for channel in channels
        ]
        for index in range(config.feature_levels - len(channels)):
            source = channels[-1] if index == 0 else width
            projections.append(nn.Sequential(nn.Conv2d(source, width, 3, stride=2, padding=1), nn.GroupNorm(32, width)))
        self.vision_projections = nn.ModuleList(projections)
        self.level_embedding = nn.Parameter(torch.zeros(config.feature_levels, width))
        self.encoder = _Encoder(config)
        self.decoder = _Decoder(config)
        self.query_embedding = nn.Embedding(config.queries, width)
        self.proposal_projection = nn.Linear(width, width)
        self.proposal_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.proposal_box_head = _BoxMLP(width, width, 4, depth=3)

    def _images(self, pixels, mask):
        backbone = self.vision_backbone(pixels)
        features, positions, visible, ratios, centers, proposals, shapes = [], [], [], [], [], [], []
        # The first extra level downsamples the final raw Swin stage.
        backbone_inputs = (*backbone, backbone[-1])
        source = backbone[-1]
        for level, projection in enumerate(self.vision_projections):
            if level < len(backbone_inputs):
                source = backbone_inputs[level]
            source = projection(source)
            height, width = source.shape[-2:]
            level_mask = F.interpolate(mask[:, None].float(), size=(height, width))[:, 0].bool()
            level_size = _valid_sizes(level_mask)
            grid = _feature_centers((height, width), source)
            geometry = level_size.clamp_min(1)[:, None]
            normalized = grid[None] / geometry
            reference = grid[None] / geometry.to(source.dtype)
            spatial_position = _image_positions(level_mask, self.width, self.config.positional_embedding_temperature)
            features.append(source.flatten(2).transpose(1, 2))
            positions.append(spatial_position.to(source.dtype) + self.level_embedding[level])
            visible.append(level_mask.flatten(1))
            ratios.append(level_size.to(source.dtype) / source.new_tensor((width, height)))
            centers.append(reference)
            proposals.append(torch.cat((normalized, torch.full_like(normalized, 0.05 * 2 ** level)), dim=-1))
            shapes.append((height, width))
        return (
            torch.cat(features, dim=1), torch.cat(positions, dim=1), torch.cat(visible, dim=1),
            torch.stack(ratios, dim=1), torch.cat(centers, dim=1), torch.cat(proposals, dim=1), shapes,
        )

    def forward(self, pixels, pixel_mask, input_ids, attention_mask, token_type_ids, box_head):
        limit = self.config.max_text_len
        ids, types, phrase_mask, text_positions = phrase_inputs(input_ids, token_type_ids, limit)
        text_mask = attention_mask[:, :limit].bool()
        text = self.text_projection(self.text_backbone(ids, types, phrase_mask, text_positions))
        text_pos = _sinusoid(text_positions.to(text.dtype) * (2 * pi), self.width).to(text.dtype)
        vision, image_pos, visible, ratios, centers, proposals, shapes = self._images(pixels, pixel_mask)
        vision, text = self.encoder(vision, text, visible, text_mask, image_pos, text_pos, phrase_mask,
                                    centers, ratios, shapes)

        valid_proposals = ((proposals > 0.01) & (proposals < 0.99)).all(-1) & visible
        encoded = self.proposal_layernorm(self.proposal_projection(vision.masked_fill(~valid_proposals[..., None], 0)))
        scores = _contrastive_scores(encoded, text, text_mask, limit).amax(-1)
        proposal_coords = torch.log(proposals / (1 - proposals)).masked_fill(~valid_proposals[..., None], torch.inf)
        proposal_coords = proposal_coords + self.proposal_box_head(encoded)
        count = self.config.queries
        if scores.size(1) < count:
            raise ValueError(f"Grounding DINO requires at least {count} spatial proposals; increase the image size")
        indices = scores.topk(count, dim=1).indices
        boxes = proposal_coords.gather(1, indices[..., None].expand(-1, -1, 4)).detach().sigmoid()
        query_ids = torch.arange(count, device=indices.device)
        queries = self.query_embedding(query_ids).to(text.dtype)[None].expand(pixels.size(0), -1, -1)
        hidden, boxes = self.decoder(queries, boxes, vision, text, visible, text_mask, ratios, shapes, box_head)
        return GroundingDinoOutput(
            logits=_contrastive_scores(hidden, text, text_mask, limit), pred_boxes=boxes, input_ids=ids,
        )


class GroundingDinoForObjectDetection(TypedModelBase):
    config_class = GroundingDinoConfig
    main_input_name = "pixel_values"
    input_modalities = ("image", "text")
    _supports_sdpa = True
    _no_split_modules = ["DonutVisionLayer", "RobertaLayer", "_EncoderLayer", "_DecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.model = _Detector(config)
        self.box_head = _BoxMLP(config.hidden_size, config.hidden_size, 4, depth=3)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, _Fusion):
            init.constant_(module.vision_scale, 1e-4)
            init.constant_(module.text_scale, 1e-4)
        if isinstance(module, _Detector):
            init.normal_(module.level_embedding)

    def get_input_embeddings(self):
        return self.model.text_backbone.embeddings.token_embedding

    @can_return_tuple
    def forward(self, pixel_values, input_ids, attention_mask=None, token_type_ids=None, pixel_mask=None, **kwargs):
        if pixel_values.ndim != 4 or not pixel_values.numel() or pixel_values.size(1) != self.config.backbone_config.channels:
            raise ValueError("Grounding DINO requires nonempty pixel_values shaped [batch, channels, height, width]")
        if pixel_values.size(0) != input_ids.size(0):
            raise ValueError("Grounding DINO requires one text prompt per image")
        batch, _, height, width = pixel_values.shape
        if pixel_mask is None:
            pixel_mask = torch.ones((batch, height, width), device=pixel_values.device, dtype=torch.bool)
        if pixel_mask.shape != (batch, height, width):
            raise ValueError("Grounding DINO pixel_mask must match the image batch and spatial dimensions")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("Grounding DINO attention_mask must match input_ids")
        return self.model(pixel_values, pixel_mask, input_ids, attention_mask, token_type_ids, self.box_head)
