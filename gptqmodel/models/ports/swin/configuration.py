# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..donut.configuration import DonutVisionConfig


class SwinConfig(DonutVisionConfig):
    model_type = "swin"
    image_size: int = 224
    embed_dim: int = 96
    depths: list | tuple = (2, 2, 6, 2)
    num_heads: list | tuple = (3, 6, 12, 24)
    window_size: int = 7
    encoder_stride: int = 32

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if len(self.depths) != 4:
            raise ValueError("Swin requires a four-stage encoder")
