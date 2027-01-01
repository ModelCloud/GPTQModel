# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


def _is_hiera_tiny(b):
    return (
        b.get("embed_dim_per_stage") == [96, 192, 384, 768]
        and b.get("blocks_per_stage") == [1, 2, 7, 2]
        and b.get("window_size_per_stage") == [8, 4, 14, 7]
        and b.get("global_attention_blocks") == [5, 7, 9]
    )


class Sam2Config(ModelingConfig):
    model_type = "sam2_video"
    vision_config: dict | None = None
    prompt_encoder_config: dict | None = None
    mask_decoder_config: dict | None = None
    image_size: int = 1024
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        b = (self.vision_config or {}).get("backbone_config", {})
        if (
            not _is_hiera_tiny(b)
            or self.image_size < 32
            or self.image_size % 32
            or (self.prompt_encoder_config or {}).get("hidden_size") != 256
            or (self.mask_decoder_config or {}).get("num_hidden_layers") != 2
        ):
            raise ValueError("SAM 2 image inference requires the Hiera Tiny layout and size divisible by 32")


class Sam2VisionConfig(ModelingConfig):
    model_type = "sam2_vision_model"
    backbone_config: dict | None = None
    backbone_channel_list: list[int] | None = None
    fpn_hidden_size: int = 256
    fpn_kernel_size: int = 1
    fpn_padding: int = 0
    fpn_stride: int = 1
    fpn_top_down_levels: list[int] | None = None
    num_feature_levels: int = 3
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        b = self.backbone_config or {}
        if (
            not _is_hiera_tiny(b)
            or b.get("num_attention_heads_per_stage", [1, 2, 4, 8]) != [1, 2, 4, 8]
            or self.backbone_channel_list not in (None, [768, 384, 192, 96])
            or self.fpn_top_down_levels not in (None, [2, 3])
            or (self.fpn_hidden_size, self.fpn_kernel_size, self.fpn_padding, self.fpn_stride) != (256, 1, 0, 1)
            or self.num_feature_levels != 3
        ):
            raise ValueError("SAM 2 vision requires the Hiera Tiny layout with a three-level pyramid")
