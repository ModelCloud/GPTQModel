# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint settings for the squeezed acoustic encoder."""

from ..wav2vec2.configuration import Wav2Vec2Config


class SEWConfig(Wav2Vec2Config):
    model_type = "sew"
    squeeze_factor: int = 2
    conv_dim: list[int] | tuple[int, ...] = (64, 128, 128, 128, 128, 256, 256, 256, 256, 512, 512, 512, 512)
    conv_kernel: list[int] | tuple[int, ...] = (10, 3, 1, 3, 1, 3, 1, 3, 1, 2, 1, 2, 1)
    conv_stride: list[int] | tuple[int, ...] = (5, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1)
    ctc_loss_reduction: str = "mean"

    @property
    def feature_norm_eps(self):
        return 1e-5

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.squeeze_factor < 1:
            raise ValueError("SEW squeeze_factor must be positive")
        if self.do_stable_layer_norm:
            raise ValueError("SEW uses post-normalized encoder blocks")
        if not self.feat_proj_layer_norm:
            raise ValueError("SEW feature projection requires layer normalization")
