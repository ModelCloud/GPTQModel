# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from math import prod

from ..pvt_v2.configuration import PvtV2Config


class PvtConfig(PvtV2Config):
    model_type = "pvt"
    attribute_map = {"sequence_reduction_ratios": "sr_ratios"}
    hidden_sizes: tuple | list = (64, 128, 320, 512)
    patch_sizes: tuple | list = (4, 2, 2, 2)
    image_size: int = 224
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if tuple(self.patch_sizes) != tuple(self.strides):
            raise ValueError("PVT requires non-overlapping patches")
        if self.image_size < 1 or self.image_size % prod(self.strides):
            raise ValueError("PVT image size must be divisible by the total stride")
