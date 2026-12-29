# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


L3_DEPTHS = (4, 4, 12, 6)


class SwiftFormerConfig(ModelingConfig):
    model_type = "swiftformer"
    attribute_map = {"embed_dims": "hidden_sizes"}
    hidden_sizes: list | tuple = (64, 128, 320, 512)
    depths: list | tuple = L3_DEPTHS
    downsamples: list | tuple = (True,) * 4
    num_channels: int = 3
    batch_norm_eps: float = 1e-5
    layer_scale_init_value: float = 1e-5
    use_layer_scale: bool = True
    mlp_ratio: int = 4
    hidden_act: str = "gelu"
    down_patch_size: int = 3
    down_stride: int = 2
    down_pad: int = 1
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if tuple(self.depths) != L3_DEPTHS or len(self.hidden_sizes) != 4 or not all(self.downsamples):
            raise ValueError("SwiftFormer L3 requires four downsampling stages with depths 4, 4, 12, 6")
        if not self.use_layer_scale or self.hidden_act != "gelu":
            raise ValueError("SwiftFormer L3 requires layer scales and GELU")
