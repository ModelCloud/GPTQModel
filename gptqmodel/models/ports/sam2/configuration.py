# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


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
            b.get("embed_dim_per_stage") != [96, 192, 384, 768]
            or b.get("blocks_per_stage") != [1, 2, 7, 2]
            or b.get("window_size_per_stage") != [8, 4, 14, 7]
            or b.get("global_attention_blocks") != [5, 7, 9]
            or self.image_size < 32
            or self.image_size % 32
            or (self.prompt_encoder_config or {}).get("hidden_size") != 256
            or (self.mask_decoder_config or {}).get("num_hidden_layers") != 2
        ):
            raise ValueError("SAM 2 image inference requires the Hiera Tiny layout and size divisible by 32")
