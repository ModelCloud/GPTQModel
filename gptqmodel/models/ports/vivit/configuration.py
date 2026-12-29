# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..vit.configuration import ViTConfig


class VivitConfig(ViTConfig):
    model_type = "vivit"
    layer_norm_eps: float = 1e-6
    hidden_act: str = "gelu_fast"
    num_frames: int = 32
    tubelet_size: tuple[int, int, int] = (2, 16, 16)

    def __post_init__(self, **kwargs):
        size = (self.num_frames, self.image_size, self.image_size)
        if len(self.tubelet_size) != 3 or any(
            step < 1 or dim < step or dim % step for dim, step in zip(size, self.tubelet_size)
        ):
            raise ValueError("ViViT requires complete spatiotemporal tubelets")
        self.patch_size = self.tubelet_size[1]
        super().__post_init__(**kwargs)
