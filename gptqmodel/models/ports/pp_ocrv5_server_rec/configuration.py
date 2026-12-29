# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the published HGNetV2-L and SVTR recognition configuration."""

from ..configuration import ModelingConfig
from ..pp_ocrv5_mobile_rec.configuration import PPOCRV5MobileRecConfig
from ..runtime import SubConfigSpec


class HGNetV2Config(ModelingConfig):
    model_type = "hgnet_v2"
    attribute_map = {"stage_num_blocks": "stage_blocks", "stage_numb_of_layers": "stage_layers"}
    stem_channels: tuple[int, ...] | list[int] = (3, 32, 48)
    stem_strides: tuple | list = (2, 1, 1, 1, 1)
    hidden_act: str = "relu"
    stage_in_channels: tuple[int, ...] | list[int] = (48, 128, 512, 1024)
    stage_mid_channels: tuple[int, ...] | list[int] = (48, 96, 192, 384)
    stage_out_channels: tuple[int, ...] | list[int] = (128, 512, 1024, 2048)
    stage_blocks: tuple[int, ...] | list[int] = (1, 1, 3, 1)
    stage_layers: tuple[int, ...] | list[int] = (6, 6, 6, 6)
    stage_kernel_size: tuple[int, ...] | list[int] = (3, 3, 5, 5)
    stage_light_block: tuple[bool, ...] | list[bool] = (False, False, True, True)
    stage_downsample: tuple[bool, ...] | list[bool] = (True, True, True, True)
    stage_downsample_strides: tuple | list = ((2, 1), (1, 2), (2, 1), (2, 1))
    use_learnable_affine_block: bool = False
    out_features: tuple[str, ...] | list[str] = ("stage1", "stage2", "stage3", "stage4")

    @property
    def output_channels(self):
        return self.stage_out_channels[self.output_stage]

    @property
    def output_stage(self):
        return int(self.out_features[-1].removeprefix("stage")) - 1

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        stage_count = len(self.stage_in_channels)
        if stage_count == 0 or any(len(field) != stage_count for field in (
            self.stage_mid_channels, self.stage_out_channels, self.stage_blocks, self.stage_layers,
            self.stage_kernel_size, self.stage_light_block, self.stage_downsample, self.stage_downsample_strides,
        )):
            raise ValueError("HGNetV2 stage settings must describe the same nonempty set of stages")
        stage_names = {f"stage{index + 1}" for index in range(stage_count)}
        if not self.out_features or not stage_names.issuperset(self.out_features):
            raise ValueError("HGNetV2 recognition requires valid output stages")


class PPOCRV5ServerRecConfig(PPOCRV5MobileRecConfig):
    model_type = "pp_ocrv5_server_rec"
    sub_configs_defaults = {"backbone_config": SubConfigSpec(HGNetV2Config)}
    backbone_config: HGNetV2Config | dict | None = None

    def __post_init__(self, **kwargs):
        if isinstance(self.backbone_config, dict) and "model_type" not in self.backbone_config:
            self.backbone_config = {"model_type": HGNetV2Config.model_type, **self.backbone_config}
        super().__post_init__(**kwargs)
