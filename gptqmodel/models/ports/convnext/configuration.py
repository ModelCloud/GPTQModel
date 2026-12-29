# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


TINY_DEPTHS = (3, 3, 9, 3)


class ConvNextConfig(ModelingConfig):
    model_type = "convnext"
    attribute_map = {"activation_function": "hidden_act"}
    mlp_ratio = 4
    dropout = 0.0
    hidden_sizes: list | tuple = (96, 192, 384, 768)
    depths: list | tuple = TINY_DEPTHS
    num_stages: int = 4
    hidden_act: str = "gelu"
    layer_scale_init_value: float = 1e-6
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    num_channels: int = 3
    image_size: int = 224
    patch_size: int = 4

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and "ConvNextForImageClassification" not in self.architectures:
            raise ValueError("ConvNeXt requires an image classification checkpoint")
        if tuple(self.depths) != TINY_DEPTHS or self.num_stages != 4 or len(self.hidden_sizes) != 4:
            raise ValueError("ConvNeXt Tiny requires four stages with depths 3, 3, 9 and 3")
        if self.hidden_act != "gelu" or self.layer_scale_init_value <= 0 or self.patch_size < 1:
            raise ValueError("ConvNeXt Tiny requires GELU, residual scales and a positive patch size")
