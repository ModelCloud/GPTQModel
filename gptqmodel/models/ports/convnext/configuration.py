# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..backbone import backbone_indices
from ..configuration import ModelingConfig


TINY_DEPTHS = (3, 3, 9, 3)


class ConvNextBaseConfig(ModelingConfig):
    attribute_map = {"activation_function": "hidden_act"}
    mlp_ratio = 4
    dropout = 0.0
    hidden_sizes: list | tuple = (96, 192, 384, 768)
    depths: list | tuple = TINY_DEPTHS
    num_stages: int = 4
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    num_channels: int = 3
    image_size: int = 224
    patch_size: int = 4
    out_indices: list | None = None
    out_features: list | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        standalone = (
            self.model_type == "convnext" and self.architectures in (["ConvNextModel"], ["ConvNextBackbone"])
        ) or (
            self.model_type == "convnextv2" and self.architectures in (["ConvNextV2Model"], ["ConvNextV2Backbone"])
        ) or (
            self.model_type == "dinov3_convnext" and self.architectures == ["DINOv3ConvNextBackbone"]
        )
        if self.architectures and self._architecture not in self.architectures and not standalone:
            raise ValueError(f"ConvNeXt requires a {self._architecture} checkpoint")
        if tuple(self.depths) != TINY_DEPTHS or self.num_stages != 4 or len(self.hidden_sizes) != 4:
            raise ValueError("ConvNeXt Tiny requires four stages with depths 3, 3, 9 and 3")
        if self.hidden_act != "gelu" or self.patch_size < 1:
            raise ValueError("ConvNeXt Tiny requires GELU and a positive patch size")
        names = ["stem", "stage1", "stage2", "stage3", "stage4"]
        self.out_indices = list(backbone_indices(names, self.out_features, self.out_indices))
        self.out_features = [names[i] for i in self.out_indices]


class ConvNextConfig(ConvNextBaseConfig):
    model_type = "convnext"
    _architecture = "ConvNextForImageClassification"
    layer_scale_init_value: float = 1e-6

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.layer_scale_init_value <= 0:
            raise ValueError("ConvNeXt requires positive residual scales")


class ConvNextV2Config(ConvNextBaseConfig):
    model_type = "convnextv2"
    _architecture = "ConvNextV2ForImageClassification"
