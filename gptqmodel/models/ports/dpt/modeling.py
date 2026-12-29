# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from ..depth_anything.modeling import (
    DepthAnythingOutput,
    DepthNeck,
    DinoV2Embeddings,
    DinoV2ModelBase,
    RelativeDepthHead,
)
from ..runtime import can_return_tuple, capture_outputs
from ..vit.modeling import ViTAttention, ViTBackbone
from .checkpoint import normalize_checkpoint_state
from .configuration import DPTConfig


class DPTEmbeddings(DinoV2Embeddings):
    interpolation_mode = "bilinear"


class DPTBackbone(ViTBackbone):
    embedder_class = DPTEmbeddings

    def __init__(self, config):
        super().__init__(config)
        self.stages = frozenset(config.backbone_out_indices)

    def forward(self, pixels, trace=False):
        state = self.embedder(pixels)
        states = [state] if trace else None
        features = []
        for index, layer in enumerate(self.encoder.layers):
            state = layer(state)
            if index in self.stages:
                features.append(state)
            if trace:
                states.append(state)
        return features, tuple(states) if trace else None


class DPTNeck(DepthNeck):
    def __init__(self, config):
        super().__init__(config)
        # The coarsest level has no skip input or corresponding released weights.
        self.fusion[0].skip_residual = None
        width = config.hidden_size
        self.readouts = nn.ModuleList(nn.Linear(2 * width, width) for _ in config.neck_hidden_sizes)

    def forward(self, features, grid):
        projected = []
        for tokens, readout in zip(features, self.readouts, strict=True):
            cls = tokens[:, :1].expand_as(tokens)
            projected.append(F.gelu(readout(torch.cat((tokens, cls), dim=-1))))
        return super().forward(projected, grid)


class DPTForDepthEstimation(DinoV2ModelBase):
    config_class = DPTConfig
    base_model_prefix = "vit"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["ViTLayer"]
    _can_record_outputs = {"attentions": ViTAttention}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.vit = DPTBackbone(config)
        self.neck = DPTNeck(config)
        self.depth_head = RelativeDepthHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return None

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, labels=None, output_hidden_states=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("DPT supports inference without training labels")
        patch = self.config.patch_size
        if pixel_values.ndim != 4 or min(pixel_values.shape[-2:]) < patch:
            raise ValueError("DPT expects a batch of images containing at least one patch")
        grid = tuple(dim // patch for dim in pixel_values.shape[-2:])
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features, states = self.vit(pixel_values, trace=trace)
        fused = self.neck(features, grid)[-1]
        depth = self.depth_head(fused, tuple(dim * patch for dim in grid))
        return DepthAnythingOutput(predicted_depth=depth, hidden_states=states)
