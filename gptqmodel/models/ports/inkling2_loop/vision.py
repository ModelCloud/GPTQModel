# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
"""Transformers wrapper for the shared Inkling 2 vision tower."""

from __future__ import annotations

from gptqmodel_torch.inkling2_vision import Inkling2LoopVisionRotary, Inkling2VisionCore

from ..model_entry import TypedPreTrainedModel
from ..runtime import BaseModelOutputWithPooling
from ..runtime import initialization as init
from .configuration import Inkling2LoopVisionConfig


class Inkling2LoopVisionModel(TypedPreTrainedModel):
    """Patch encoder that turns one image token's patch block into one embedding."""

    config_class = Inkling2LoopVisionConfig
    config: Inkling2LoopVisionConfig
    base_model_prefix = "vision_tower"
    _can_set_experts_implementation_cached_value = True
    main_input_name = "pixel_values"
    _no_split_modules = ["Inkling2LoopVisionLayer"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Inkling2LoopVisionRotary):
            # Checkpoint loading materializes non-persistent meta buffers as empty tensors.
            init.copy_(module.inv_freq, module._compute_inv_freq(module.inv_freq.device))

    def __init__(self, config: Inkling2LoopVisionConfig):
        super().__init__(config)
        Inkling2VisionCore.init_vision_layers(self, config)
        self.post_init()

    def forward(self, pixel_values, image_grid_thw, cu_seqlens=None, **kwargs):
        hidden, pooled = Inkling2VisionCore.forward(self, pixel_values, image_grid_thw, cu_seqlens=cu_seqlens, **kwargs)
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=pooled)


__all__ = ["Inkling2LoopVisionModel"]
