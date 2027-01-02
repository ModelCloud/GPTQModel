# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import FEATURE, SDPA
from gptqmodel_torch.execution_traits import Objective

from ..donut.modeling import DonutVisionEncoder
from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutputWithPooling, ModelOutput, SequenceClassifierOutput, can_return_tuple
from .checkpoint import normalize_checkpoint_state
from .configuration import SwinConfig


class SwinEncoder(DonutVisionEncoder):
    config_class = SwinConfig
    attn_features = DonutVisionEncoder.attn_features | {FEATURE.ATTN_SDPA}

    def _stage_kwargs(self, config, index):
        return {"divide_scaling": False, "model_dtype_softmax": False}


class SwinBackboneModel(TypedModelBase):
    config_class = SwinConfig
    encoder_class = SwinEncoder
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.encoder = self.encoder_class(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def get_input_embeddings(self):
        return self.encoder.patch_embedding.proj


class SwinModel(SwinBackboneModel):
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        features = self.encoder(pixel_values, return_dict=True, **kwargs)
        hidden = self.final_layernorm(features.last_hidden_state)
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden, pooler_output=hidden.mean(dim=1),
            hidden_states=features.hidden_states, attentions=features.attentions,
        )


class SwinForImageClassification(SwinBackboneModel):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        features = self.encoder(pixel_values, return_dict=True, **kwargs)
        pooled = self.final_layernorm(features.last_hidden_state).mean(dim=1)
        return SequenceClassifierOutput(
            logits=self.classifier(pooled), hidden_states=features.hidden_states, attentions=features.attentions,
        )


@dataclass
class SwinReconstructionOutput(ModelOutput):
    loss: torch.Tensor | None = None
    reconstruction: torch.Tensor | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None


def reconstruction_decoder(config):
    stride = config.encoder_stride
    return nn.Sequential(
        nn.Conv2d(config.hidden_size, config.channels * stride**2, 1),
        nn.PixelShuffle(stride),
    )


def masked_pixel_loss(pixel_values, reconstruction, bool_masked_pos, patch):
    if bool_masked_pos is None:
        return None
    batch, channels, height, width = pixel_values.shape
    mask = bool_masked_pos.reshape(batch, 1, height // patch, width // patch)
    mask = mask.repeat_interleave(patch, 2).repeat_interleave(patch, 3)
    return ((pixel_values - reconstruction).abs() * mask).sum() / (mask.sum() + 1e-5) / channels


class SwinForMaskedImageModeling(SwinBackboneModel):
    def __init__(self, config):
        super().__init__(config)
        stride = config.encoder_stride
        if config.patch_size != (stride // 8,) * 2 or stride % 8:
            raise ValueError("Swin reconstruction requires encoder_stride equal to eight patch widths")
        self.encoder.patch_embedding.mask_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.decoder = reconstruction_decoder(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, bool_masked_pos=None, **kwargs):
        batch, _, height, width = pixel_values.shape
        stride = self.config.encoder_stride
        patch = self.config.patch_size[0]
        if height % stride or width % stride:
            raise ValueError("Swin reconstruction dimensions must be multiples of encoder_stride")
        if bool_masked_pos is not None:
            if bool_masked_pos.dtype != torch.bool or bool_masked_pos.shape != (batch, height * width // patch**2):
                raise ValueError("bool_masked_pos requires one boolean per patch per image")
        features = self.encoder(pixel_values, bool_masked_pos=bool_masked_pos, return_dict=True, **kwargs)
        hidden = self.final_layernorm(features.last_hidden_state)
        reconstruction = self.decoder(hidden.transpose(1, 2).unflatten(-1, (height // stride, width // stride)))
        loss = masked_pixel_loss(pixel_values, reconstruction, bool_masked_pos, patch)
        return SwinReconstructionOutput(loss, reconstruction, features.hidden_states, features.attentions)
