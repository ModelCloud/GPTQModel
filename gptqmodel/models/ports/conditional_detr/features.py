# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Expose conditional object queries, spatial memory and normalized centers."""

from dataclasses import dataclass

import torch

from gptqmodel.capabilities import SDPA

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple
from .configuration import ConditionalDetrConfig
from .modeling import ConditionalDetrModel as ConditionalDetrCore


@dataclass
class ConditionalDetrFeatures(ModelOutput):
    last_hidden_state: torch.Tensor | None = None
    encoder_last_hidden_state: torch.Tensor | None = None
    reference_points: torch.Tensor | None = None


class ConditionalDetrModel(TypedModelBase):
    config_class = ConditionalDetrConfig
    main_input_name = "pixel_values"
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.model = ConditionalDetrCore(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, pixel_mask=None, **kwargs):
        if pixel_values.ndim != 4 or not pixel_values.numel() or pixel_values.shape[1] != 3:
            raise ValueError("Conditional DETR requires nonempty RGB batches")
        if pixel_mask is not None and pixel_mask.shape != pixel_values[:, 0].shape:
            raise ValueError("Expected a BHW pixel mask")
        (queries, centers), memory = self.model(pixel_values, pixel_mask)
        return ConditionalDetrFeatures(
            last_hidden_state=queries,
            encoder_last_hidden_state=memory,
            reference_points=centers.sigmoid().transpose(0, 1),
        )
