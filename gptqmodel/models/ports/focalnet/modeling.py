# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FocalNet Tiny features and classification with spatially gated depthwise context."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..convnext.modeling import ChannelNorm
from ..donut.modeling import DonutVisionMLP
from ..model_entry import TypedModelBase
from ..runtime import ImageClassifierOutput, ModelOutput, can_return_tuple
from ..segformer.modeling import _pixels, _tokens
from .checkpoint import normalize_checkpoint_state
from .configuration import FocalNetConfig


class PatchProjection(nn.Module):
    def __init__(self, source, width, step, eps):
        super().__init__()
        self.step = step
        self.projection = nn.Conv2d(source, width, step, stride=step)
        self.norm = ChannelNorm(width, eps=eps)

    def forward(self, grid):
        height, width = grid.shape[-2:]
        if height % self.step or width % self.step:
            grid = F.pad(grid, (0, -width % self.step, 0, -height % self.step))
        return self.norm(self.projection(grid))


class FocalModulation(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.projection_in = nn.Linear(width, 2 * width + 3)
        self.focal_layers = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, k, padding=k // 2, groups=width, bias=False), nn.GELU())
            for k in (3, 5)
        )
        self.projection_context = nn.Conv2d(width, width, 1)
        self.projection_out = nn.Linear(width, width)

    def forward(self, tokens, shape):
        projected = _pixels(self.projection_in(tokens), shape).contiguous()
        query, context, gates = projected.split((self.width, self.width, 3), dim=1)
        near = self.focal_layers[0](context)
        far = self.focal_layers[1](near)
        global_context = F.gelu(far.mean(-1, keepdim=True).mean(-2, keepdim=True))
        combined = near * gates[:, :1] + far * gates[:, 1:2] + global_context * gates[:, 2:]
        return self.projection_out(_tokens(query * self.projection_context(combined)))


class FocalBlock(nn.Module):
    def __init__(self, config, width, downsample):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.modulation = FocalModulation(width)
        self.norm2 = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = DonutVisionMLP(config, width)
        self.downsample = PatchProjection(width, 2 * width, 2, config.layer_norm_eps) if downsample else nn.Identity()

    def forward(self, hidden_states, **kwargs):
        shape = hidden_states.shape[-2:]
        tokens = _tokens(hidden_states)
        tokens = tokens + self.modulation(self.norm1(tokens), shape)
        tokens = tokens + self.mlp(self.norm2(tokens))
        return self.downsample(_pixels(tokens, shape).contiguous())


class FocalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList()
        self.stage_ends = set()
        for stage, depth in enumerate(config.depths):
            width = config.embed_dim << stage
            for index in range(depth):
                downsample = index == depth - 1 and stage < len(config.depths) - 1
                self.layers.append(FocalBlock(config, width, downsample))
            self.stage_ends.add(len(self.layers))

    def forward(self, grid, output_hidden_states):
        states = [grid] if output_hidden_states else []
        for index, layer in enumerate(self.layers, 1):
            grid = layer(grid)
            if output_hidden_states and index in self.stage_ends:
                states.append(grid)
        return _tokens(grid), tuple(states) or None


@dataclass
class FocalNetOutput(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    pooler_output: torch.Tensor | None = None
    hidden_states: tuple | None = None
    reshaped_hidden_states: tuple | None = None


class FocalNetBase(TypedModelBase):
    config_class = FocalNetConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = PatchProjection(config.channels, config.embed_dim, config.patch_size, config.layer_norm_eps)
        self.encoder = FocalEncoder(config)
        width = config.embed_dim << (len(config.depths) - 1)
        self.layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def get_input_embeddings(self):
        return self.embeddings.projection

    def _features(self, pixel_values, output_hidden_states):
        pixels = pixel_values.to(dtype=self.get_input_embeddings().weight.dtype)
        tokens, grids = self.encoder(self.embeddings(pixels), output_hidden_states)
        tokens = self.layernorm(tokens)
        return FocalNetOutput(
            last_hidden_state=tokens,
            pooler_output=tokens.mean(dim=1),
            hidden_states=tuple(_tokens(grid) for grid in grids) if grids else None,
            reshaped_hidden_states=grids,
        )


class FocalNetModel(FocalNetBase):
    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, **kwargs):
        return self._features(pixel_values, output_hidden_states)


class FocalNetForImageClassification(FocalNetBase):
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(self.layernorm.normalized_shape[0], config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        if labels is not None:
            raise ValueError("FocalNet supports classifier inference only")
        output = self._features(pixel_values, output_hidden_states)
        return ImageClassifierOutput(logits=self.classifier(output.pooler_output), hidden_states=output.hidden_states)
