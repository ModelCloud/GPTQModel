# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DINOv2 spatial tokens fused into a dense relative depth map."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE

from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPMLP, CLIPAttn
from ..runtime import GradientCheckpointingLayer, ModelOutput, can_return_tuple, capture_outputs
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import DepthAnythingConfig


class DinoV2Embeddings(nn.Module):
    antialias = False
    interpolation_mode = "bicubic"

    def __init__(self, config, *, patch_channels=None, position_grid=None):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.position_grid = position_grid if position_grid is not None else config.image_size // config.patch_size
        self.patch_embedding = nn.Conv2d(
            config.channels if patch_channels is None else patch_channels, width, config.patch_size, stride=config.patch_size,
        )
        self.class_embedding = nn.Parameter(torch.empty(1, 1, width))
        self.position_embedding = nn.Parameter(torch.empty(1, 1 + self.position_grid ** 2, width))
        self.mask_embedding = nn.Parameter(torch.empty(1, width)) if config.use_mask_token else None
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def image_positions(self, grid):
        side = self.position_grid
        position = self.position_embedding
        if grid == (side, side):
            return position
        spatial = position[:, 1:].unflatten(1, (side, side)).permute(0, 3, 1, 2)
        resized = F.interpolate(spatial.float(), size=grid, mode=self.interpolation_mode, align_corners=False,
                                antialias=self.antialias)
        return torch.cat((position[:, :1], resized.to(position.dtype).flatten(2).transpose(1, 2)), dim=1)

    def forward(self, pixel_values, bool_masked_pos=None):
        patches = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype))
        tokens = patches.flatten(2).transpose(1, 2)
        if bool_masked_pos is not None:
            if self.mask_embedding is None or bool_masked_pos.shape != tokens.shape[:2]:
                raise ValueError("DINOv2 masking requires one flag per patch and a mask embedding")
            tokens = torch.where(bool_masked_pos.unsqueeze(-1), self.mask_embedding.to(tokens), tokens)
        tokens = torch.cat((self.class_embedding.expand(patches.shape[0], -1, -1), tokens), dim=1)
        return self.dropout(tokens + self.image_positions(patches.shape[-2:]))


class DinoV2Attn(CLIPAttn):
    is_causal = False


class DinoV2LayerScale(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.initial_scale = config.layerscale_value
        self.weight = nn.Parameter(torch.empty(config.hidden_size))

    def forward(self, states):
        return states * self.weight


class DinoV2Layer(GradientCheckpointingLayer):
    attn_class = DinoV2Attn
    mlp_class = CLIPMLP

    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = self.attn_class(config, qkv_bias=config.qkv_bias)
        self.attn_scale = DinoV2LayerScale(config)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = self.mlp_class(config)
        self.mlp_scale = DinoV2LayerScale(config)

    def forward(self, hidden_states, attention_mask=None, use_cache=False):
        attn, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask)
        hidden_states = hidden_states + self.attn_scale(attn)
        return hidden_states + self.mlp_scale(self.mlp(self.post_attn_layernorm(hidden_states)))


class DinoV2Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.out_indices = frozenset(config.out_indices)
        self.layers = nn.ModuleList(DinoV2Layer(config) for _ in range(config.layers_hidden))

    def forward(self, state, trace=False):
        features = []
        hidden_states = [state] if trace else None
        for index, layer in enumerate(self.layers, 1):
            state = layer(state)
            if index in self.out_indices:
                features.append(state)
            if trace:
                hidden_states.append(state)
        return features, tuple(hidden_states) if trace else None


class DinoV2Backbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedder = DinoV2Embeddings(config)
        self.encoder = DinoV2Encoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.apply_layernorm = config.apply_layernorm

    def forward(self, pixels, trace=False):
        features, states = self.encoder(self.embedder(pixels), trace=trace)
        if self.apply_layernorm:
            features = [self.final_layernorm(feature) for feature in features]
        return features, states


class DepthReassembly(nn.Module):
    def __init__(self, inputs, width, factor):
        super().__init__()
        self.projection = nn.Conv2d(inputs, width, 1)
        if factor > 1:
            factor = int(factor)
            self.resize = nn.ConvTranspose2d(width, width, factor, stride=factor)
        elif factor == 1:
            self.resize = nn.Identity()
        else:
            self.resize = nn.Conv2d(width, width, 3, stride=2, padding=1)

    def forward(self, tokens, grid):
        patches = tokens[:, 1:].unflatten(1, grid).permute(0, 3, 1, 2).contiguous()
        return self.resize(self.projection(patches))


class DepthResidual(nn.Module):
    def __init__(self, width, batch_norm=False):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=not batch_norm)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=not batch_norm)
        self.batch_norm1 = nn.BatchNorm2d(width) if batch_norm else nn.Identity()
        self.batch_norm2 = nn.BatchNorm2d(width) if batch_norm else nn.Identity()

    def forward(self, state):
        hidden = self.batch_norm1(self.conv1(F.relu(state)))
        return state + self.batch_norm2(self.conv2(F.relu(hidden)))


class DepthFusion(nn.Module):
    def __init__(self, width, batch_norm=False):
        super().__init__()
        self.skip_residual = DepthResidual(width, batch_norm)
        self.refine_residual = DepthResidual(width, batch_norm)
        self.projection = nn.Conv2d(width, width, 1)

    def forward(self, state, target, skip=None):
        if skip is not None:
            if skip.shape[-2:] != state.shape[-2:]:
                skip = F.interpolate(skip, size=state.shape[-2:], mode="bilinear", align_corners=False)
            state = state + self.skip_residual(skip)
        state = self.refine_residual(state)
        return self.projection(F.interpolate(state, size=target, mode="bilinear", align_corners=True))


class DepthNeck(nn.Module):
    def __init__(self, config, *, batch_norm=False):
        super().__init__()
        widths = config.neck_hidden_sizes
        fusion_width = config.fusion_hidden_size
        self.reassembly = nn.ModuleList(
            DepthReassembly(config.reassemble_hidden_size, width, factor)
            for width, factor in zip(widths, config.reassemble_factors, strict=True)
        )
        self.laterals = nn.ModuleList(nn.Conv2d(width, fusion_width, 3, padding=1, bias=False) for width in widths)
        self.fusion = nn.ModuleList(DepthFusion(fusion_width, batch_norm) for _ in widths)

    def forward(self, features, grid):
        pyramid = [
            lateral(reassemble(tokens, grid))
            for tokens, reassemble, lateral in zip(features, self.reassembly, self.laterals, strict=True)
        ]
        return self.fuse(pyramid)

    @staticmethod
    def fusion_targets(pyramid):
        targets = [level.shape[-2:] for level in reversed(pyramid[:-1])]
        targets.append(tuple(2 * dim for dim in pyramid[0].shape[-2:]))
        return targets

    def fuse(self, pyramid):
        targets = self.fusion_targets(pyramid)
        state = self.fusion[0](pyramid[-1], targets[0])
        outputs = [state]
        for fuse, target, skip in zip(self.fusion[1:], targets[1:], reversed(pyramid[:-1]), strict=True):
            state = fuse(state, target, skip)
            outputs.append(state)
        return outputs


class RelativeDepthHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.fusion_hidden_size
        self.conv1 = nn.Conv2d(width, width // 2, 3, padding=1)
        self.conv2 = nn.Conv2d(width // 2, config.head_hidden_size, 3, padding=1)
        self.conv3 = nn.Conv2d(config.head_hidden_size, 1, 1)
        self.max_depth = config.max_depth

    def forward(self, state, output_size):
        pixels = F.interpolate(self.conv1(state), size=output_size, mode="bilinear", align_corners=True)
        return F.relu(self.conv3(F.relu(self.conv2(pixels))))[:, 0] * self.max_depth


@dataclass
class DepthAnythingOutput(ModelOutput):
    loss: torch.Tensor | None = None
    predicted_depth: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class DinoV2ModelBase(TypedModelBase):
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DinoV2Embeddings):
            init.trunc_normal_(module.class_embedding, std=module.config.initializer_range)
            init.trunc_normal_(module.position_embedding, std=module.config.initializer_range)
            if module.mask_embedding is not None:
                init.zeros_(module.mask_embedding)
        elif isinstance(module, DinoV2LayerScale):
            init.constant_(module.weight, module.initial_scale)


class DepthAnythingForDepthEstimation(DinoV2ModelBase):
    config_class = DepthAnythingConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = DinoV2ModelBase.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["DinoV2Layer"]
    _can_record_outputs = {"attentions": DinoV2Attn}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.backbone = DinoV2Backbone(config.backbone_config)
        self.neck = DepthNeck(config)
        self.depth_head = RelativeDepthHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return None

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, labels=None, output_hidden_states=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("Depth Anything supports inference without training labels")
        patch = self.config.patch_size
        if pixel_values.ndim != 4 or min(pixel_values.shape[-2:]) < patch:
            raise ValueError("Depth Anything expects batched image tensors at least one patch wide and tall")
        grid = tuple(dim // patch for dim in pixel_values.shape[-2:])
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features, states = self.backbone(pixel_values, trace=trace)
        fused = self.neck(features, grid)
        depth = self.depth_head(fused[self.config.head_in_index], tuple(dim * patch for dim in grid))
        return DepthAnythingOutput(predicted_depth=depth, hidden_states=states)
