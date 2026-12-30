# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..swin.configuration import SwinConfig


class Swinv2Config(SwinConfig):
    model_type = "swinv2"
    image_size: int = 256
    window_size: int = 8
    pretrained_window_sizes: list | tuple = (0, 0, 0, 0)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.pretrained_window_sizes is None:
            self.pretrained_window_sizes = (0, 0, 0, 0)
        if (len(self.pretrained_window_sizes) != 4
                or any(entry < 0 for entry in self.pretrained_window_sizes)
                or self.window_size < 1):
            raise ValueError("SwinV2 expects four non-negative pretrained window sizes and a positive window size")
