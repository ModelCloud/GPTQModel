# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple, capture_outputs
from ..runtime import initialization as init
from ..vit.modeling import ViTAttn, ViTBackbone, ViTLayer
from ..vit_msn.modeling import ViTMSNModel
from .checkpoint import feature_key, normalize_checkpoint_state
from .configuration import DeiTConfig


@dataclass
class DeiTClassifierOutput(ModelOutput):
    logits: torch.Tensor | None = None
    cls_logits: torch.Tensor | None = None
    distillation_logits: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class DeiTEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.side = config.image_size // config.patch_size
        self.patch_embedding = nn.Conv2d(config.channels, width, config.patch_size, stride=config.patch_size)
        self.class_embedding = nn.Parameter(torch.empty(1, 1, width))
        self.distillation_embedding = nn.Parameter(torch.empty(1, 1, width))
        self.position_embedding = nn.Parameter(torch.empty(1, self.side**2 + 2, width))
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, pixels):
        patches = self.patch_embedding(pixels.to(self.patch_embedding.weight.dtype))
        prefix = torch.cat((self.class_embedding, self.distillation_embedding), dim=1)
        tokens = torch.cat((prefix.expand(pixels.size(0), -1, -1), patches.flatten(2).transpose(1, 2)), dim=1)
        positions = self.position_embedding
        grid = patches.shape[-2:]
        if grid != (self.side, self.side):
            spatial = positions[:, 2:].transpose(1, 2).unflatten(-1, (self.side, self.side))
            resized = F.interpolate(spatial, size=grid, mode="bicubic", align_corners=False)
            positions = torch.cat((positions[:, :2], resized.flatten(2).transpose(1, 2)), dim=1)
        return self.dropout(tokens + positions)


def _init_embeddings(module, config):
    if isinstance(module, DeiTEmbeddings):
        for embedding in (module.class_embedding, module.distillation_embedding, module.position_embedding):
            init.trunc_normal_(embedding, std=config.initializer_range)


class DeiTModel(ViTMSNModel):
    config_class = DeiTConfig
    embedding_class = DeiTEmbeddings
    base_model_prefix = "deit"
    _keys_to_ignore_on_load_unexpected = [r"^(cls_classifier|distillation_classifier)\.(weight|bias)$"]

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, key_fn=feature_key)

    def _init_weights(self, module):
        super()._init_weights(module)
        _init_embeddings(module, self.config)


class DeiTBackbone(ViTBackbone):
    embedder_class = DeiTEmbeddings


class _DeiTClassifier(TypedModelBase):
    config_class = DeiTConfig
    base_model_prefix = "deit"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = SDPA
    no_split_modules = ["ViTLayer"]
    _can_record_outputs = {"attentions": ViTAttn, "hidden_states": ViTLayer}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.deit = DeiTBackbone(config)

    def _init_weights(self, module):
        super()._init_weights(module)
        _init_embeddings(module, self.config)

    def get_input_embeddings(self):
        return None

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, interpolate_pos_encoding=False, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("DeiT supports inference only")
        if pixel_values.ndim != 4 or pixel_values.size(1) != self.config.channels:
            raise ValueError("DeiT requires batched channel-first pixels")
        if not interpolate_pos_encoding and pixel_values.shape[-2:] != (self.config.image_size,) * 2:
            raise ValueError("DeiT requires the configured image size or interpolate_pos_encoding=True")
        return self._classify(self.deit(pixel_values))


class DeiTForImageClassification(_DeiTClassifier):
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def _classify(self, tokens):
        return DeiTClassifierOutput(logits=self.classifier(tokens[:, 0]))


class DeiTForImageClassificationWithTeacher(_DeiTClassifier):
    def __init__(self, config):
        super().__init__(config)
        self.cls_classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.distillation_classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def _classify(self, tokens):
        cls = self.cls_classifier(tokens[:, 0])
        teacher = self.distillation_classifier(tokens[:, 1])
        return DeiTClassifierOutput(logits=(cls + teacher) * 0.5, cls_logits=cls, distillation_logits=teacher)
