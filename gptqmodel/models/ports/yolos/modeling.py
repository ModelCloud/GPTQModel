# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""YOLOS Tiny combines learned detection tokens with spatial patches."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA

from ..d_fine.decoder import RegressionHead
from ..d_fine.modeling import DFineDetectionOutput
from ..model_entry import TypedModelBase
from ..runtime import can_return_tuple
from ..runtime import initialization as init
from ..vit.checkpoint import normalize_checkpoint_state
from ..vit.modeling import ViTBackbone
from ..vit_msn.modeling import ViTMSNModel
from .checkpoint import feature_key
from .configuration import YolosConfig


class YolosEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        patch = config.patch_size
        width = config.hidden_size
        self.grid = tuple(side // patch for side in config.image_size)
        count = config.num_detection_tokens
        self.patch_embedding = nn.Conv2d(config.channels, width, patch, stride=patch)
        self.class_embedding = nn.Parameter(torch.empty(1, 1, width))
        self.detection_tokens = nn.Parameter(torch.empty(1, count, width))
        self.position_embedding = nn.Parameter(torch.empty(1, 1 + self.grid[0] * self.grid[1] + count, width))

    def forward(self, pixels):
        patches = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))
        batch = patches.shape[0]
        tokens = torch.cat((self.class_embedding.expand(batch, -1, -1), patches.flatten(2).transpose(1, 2),
                            self.detection_tokens.expand(batch, -1, -1)), dim=1)
        cls, spatial, queries = self.position_embedding.split((1, self.grid[0] * self.grid[1],
                                                               self.detection_tokens.shape[1]), dim=1)
        spatial = spatial.transpose(1, 2).unflatten(-1, self.grid)
        spatial = F.interpolate(spatial, size=patches.shape[-2:], mode="bicubic", align_corners=False)
        return tokens + torch.cat((cls, spatial.flatten(2).transpose(1, 2), queries), dim=1)


class YolosBackbone(ViTBackbone):
    embedder_class = YolosEmbeddings


class YolosInitialization:
    def _init_weights(self, module):
        if isinstance(module, YolosEmbeddings):
            for parameter in module.parameters(recurse=False):
                init.normal_(parameter, std=self.config.initializer_range)
        else:
            super()._init_weights(module)


class YolosModel(YolosInitialization, ViTMSNModel):
    config_class = YolosConfig
    embedding_class = YolosEmbeddings
    _keys_to_ignore_on_load_unexpected = [r"^class_labels_classifier[.]", r"^bbox_predictor[.]"]

    @staticmethod
    def _normalize_checkpoint_state_dict(state):
        return normalize_checkpoint_state(state, key_fn=feature_key)

    def forward(self, pixel_values, use_cache=False, **kwargs):
        return super().forward(pixel_values, interpolate_pos_encoding=True, **kwargs)


class YolosForObjectDetection(YolosInitialization, TypedModelBase):
    config_class = YolosConfig
    base_model_prefix = "vit"
    input_modalities = ("image",)
    main_input_name = "pixel_values"
    attn_features = SDPA
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.vit = YolosBackbone(config)
        width = config.hidden_size
        self.class_labels_classifier = RegressionHead(width, width, config.num_labels + 1, 3)
        self.bbox_predictor = RegressionHead(width, width, 4, 3)
        self.post_init()

    def get_input_embeddings(self):
        return self.vit.embedder.patch_embedding

    @can_return_tuple
    def forward(self, pixel_values, use_cache=False):
        states = self.vit(pixel_values)
        queries = states[:, -self.config.num_detection_tokens:]
        return DFineDetectionOutput(logits=self.class_labels_classifier(queries),
                                    pred_boxes=self.bbox_predictor(queries).sigmoid(), last_hidden_state=states)
