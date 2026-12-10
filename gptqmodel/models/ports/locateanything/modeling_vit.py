# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/locateanything/SPEC.md; see NOTICE.
"""Integrated MoonViT wrapper for LocateAnything."""

from transformers.modeling_utils import PreTrainedModel

from gptqmodel_torch.locateanything_vision import (
    MoonViT,
    MoonViTPositionTable,
    apply_rope_2d,
    merge_patches,
    rope_2d_frequencies,
)

from .configuration_locateanything import MoonViTConfig


class MoonViTPreTrainedModel(MoonViT, PreTrainedModel):
    config_class = MoonViTConfig
    config: MoonViTConfig
    base_model_prefix = "vision_model"
    main_input_name = "pixel_values"
    _supports_sdpa = True
    _supports_flash_attn = False
    _no_split_modules = ["MoonViTBlock"]

    def __init__(self, config: MoonViTConfig):
        if config._attn_implementation == "flash_attention_2":
            config._attn_implementation = "sdpa"
        super().__init__(config)
        self.build_vision(config)
        self.post_init()


__all__ = ["MoonViTPositionTable", "MoonViTPreTrainedModel", "apply_rope_2d", "merge_patches", "rope_2d_frequencies"]
