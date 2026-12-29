# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..segformer.configuration import SegformerConfig


class GLPNConfig(SegformerConfig):
    model_type = "glpn"
    hidden_sizes: tuple | list = (64, 128, 320, 512)
    depths: tuple | list = (3, 8, 27, 3)
    decoder_hidden_size: int = 64
    head_in_index: int = -1
    max_depth: float = 10.0

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.head_in_index != -1 or tuple(self.strides) != (4, 2, 2, 2):
            raise ValueError("GLPN requires the final decoder output and strides 4, 2, 2, 2")
        if self.max_depth <= 0 or self.decoder_hidden_size < 2:
            raise ValueError("GLPN requires positive max_depth and at least two decoder channels")
