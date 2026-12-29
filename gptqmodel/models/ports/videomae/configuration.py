# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..vit.configuration import ViTConfig


class VideoMAEConfig(ViTConfig):
    model_type = "videomae"
    layer_norm_eps: float = 1e-12
    num_frames: int = 16
    tubelet_size: int = 2
    use_mean_pooling: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.tubelet_size < 1 or self.num_frames < 1 or self.num_frames % self.tubelet_size:
            raise ValueError("VideoMAE requires complete temporal tubelets")
        if not self.use_mean_pooling:
            raise ValueError("VideoMAE classification requires a mean-pooling checkpoint")
