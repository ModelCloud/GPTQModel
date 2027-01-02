# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Video features and class-token action classification."""

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutput, SequenceClassifierOutput, can_return_tuple, capture_outputs
from ..vit.modeling import ViTAttn, ViTBackbone, ViTLayer
from .checkpoint import normalize_checkpoint_state
from .configuration import VivitConfig


class VivitEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        shape = config.tubelet_size
        frames, height, width = shape
        count = (config.num_frames // frames) * (config.image_size // height) * (config.image_size // width)
        self.patch_embedding = nn.Conv3d(config.channels, config.hidden_size, shape, stride=shape)
        self.class_embedding = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.position_embedding = nn.Parameter(torch.zeros(1, count + 1, config.hidden_size))
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, pixels):
        video = pixels.transpose(1, 2).to(self.patch_embedding.weight.dtype)
        tokens = self.patch_embedding(video).flatten(2).transpose(1, 2)
        prefix = self.class_embedding.expand(tokens.shape[0], -1, -1)
        return self.dropout(torch.cat((prefix, tokens), dim=1) + self.position_embedding)


class VivitBackbone(ViTBackbone):
    embedder_class = VivitEmbeddings


class VivitBase(TypedModelBase):
    config_class = VivitConfig
    base_model_prefix = "vivit"
    main_input_name = "pixel_values"
    input_modalities = ("video",)
    attn_features = SDPA
    no_split_modules = ["ViTLayer"]
    _can_record_outputs = {"attentions": ViTAttn, "hidden_states": ViTLayer}
    _owns_checkpoint_key_normalization = True
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.vivit = VivitBackbone(config)

    def get_input_embeddings(self):
        return None

    def _features(self, pixel_values):
        config = self.config
        if pixel_values.shape[1:] != (config.num_frames, config.channels, config.image_size, config.image_size):
            raise ValueError("ViViT expects a batch of clips with the configured frame count and dimensions")
        return self.vivit(pixel_values)


class VivitModel(VivitBase):
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(?:weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        return BaseModelOutput(last_hidden_state=self._features(pixel_values))


class VivitForVideoClassification(VivitBase):
    objective = Objective.VIDEO_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("ViViT supports classifier inference only")
        return SequenceClassifierOutput(logits=self.classifier(self._features(pixel_values)[:, 0]))
