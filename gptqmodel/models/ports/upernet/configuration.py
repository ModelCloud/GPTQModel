# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..convnext.configuration import ConvNextConfig
from ..runtime import SubConfigSpec


class UperNetConfig(ModelingConfig):
    model_type = "upernet"
    sub_configs_defaults = {"backbone_config": SubConfigSpec(ConvNextConfig)}
    backbone_config: ConvNextConfig | dict | None = None
    hidden_size: int = 512
    pool_scales: list[int] | tuple[int, ...] = (1, 2, 3, 6)
    auxiliary_channels: int = 256
    auxiliary_in_channels: int = 384
    auxiliary_num_convs: int = 1
    auxiliary_concat_input: bool = False
    use_auxiliary_head: bool = True
    initializer_range: float = 0.02
    use_cache: bool = False
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if self.backbone_config is None:
            self.backbone_config = ConvNextConfig()
        elif isinstance(self.backbone_config, dict):
            if self.backbone_config.get("model_type") != "convnext":
                raise ValueError("UperNet requires ConvNeXt Tiny")
            stages = ["stage1", "stage2", "stage3", "stage4"]
            if self.backbone_config.get("out_features", stages) != stages:
                raise ValueError("UperNet requires all four ConvNeXt stages in order")
            self.backbone_config = ConvNextConfig.from_dict(self.backbone_config)
        super().__post_init__(**kwargs)
        if self.use_auxiliary_head and (
            self.auxiliary_num_convs != 1
            or self.auxiliary_concat_input
            or self.auxiliary_in_channels != self.backbone_config.hidden_sizes[-2]
        ):
            raise ValueError("UperNet requires a single auxiliary convolution on stage three")
        if min(self.pool_scales, default=0) < 1:
            raise ValueError("UperNet requires positive pooling scales")
