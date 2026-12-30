# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..donut.configuration import DonutVisionConfig


class Swin2SRConfig(DonutVisionConfig):
    model_type = "swin2sr"
    image_size: int = 64
    patch_size: int | list | tuple = 1
    embed_dim: int = 60
    depths: list | tuple = (6, 6, 6, 6)
    num_heads: list | tuple = (6, 6, 6, 6)
    window_size: int = 8
    mlp_ratio: float = 2.0
    img_range: float = 1.0
    upscale: int = 2
    upsampler: str = "pixelshuffledirect"
    resi_connection: str = "1conv"
    path_norm: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.upsampler != "pixelshuffledirect" or self.resi_connection != "1conv":
            raise ValueError("Swin2SR supports lightweight direct pixel shuffle with one convolution per stage")
        if self.channels != 3 or self.patch_size != (1, 1) or not self.path_norm:
            raise ValueError("Swin2SR requires RGB and normalized single-pixel patches")
        if any(self.embed_dim % heads for heads in self.heads) or self.img_range <= 0 or self.upscale < 1:
            raise ValueError("Invalid Swin2SR stage or reconstruction geometry")
        if any(depth != 6 for depth in self.depths):
            raise ValueError("Lightweight Swin2SR requires six layers per residual stage")
        self.hidden_size = self.embed_dim
