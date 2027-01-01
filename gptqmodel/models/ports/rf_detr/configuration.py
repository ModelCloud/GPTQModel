# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..configuration import ModelingConfig
from ..depth_anything.configuration import DepthAnythingDinoV2Config
from ..runtime import SubConfigSpec


class RfBackboneConfig(DepthAnythingDinoV2Config):
    model_type = "rf_detr_dinov2"
    image_size: int = 384
    patch_size: int = 16
    num_windows: int = 2
    window_block_indexes: list[int] | tuple[int, ...] = (0, 1, 2, 4, 5, 7, 8, 10, 11)

    def __post_init__(self, **kwargs):
        self.reshape_hidden_states = False
        super().__post_init__(**kwargs)
        if self.num_windows < 1 or self.image_size // self.patch_size % self.num_windows:
            raise ValueError("RF-DETR windows must tile the patch grid")


class RfDetrConfig(ModelingConfig):
    model_type = "rf_detr"
    attribute_map = {"d_model": "hidden_size", "num_feature_levels": "feature_levels"}
    sub_configs_defaults = {"backbone_config": SubConfigSpec(RfBackboneConfig)}
    backbone_config: RfBackboneConfig | dict | None = None
    hidden_size: int = 256
    feature_levels: int = 1
    num_queries: int = 300
    group_detr: int = 13
    decoder_layers: int = 2
    decoder_cross_attention_heads: int = 16
    decoder_self_attention_heads: int = 8
    decoder_n_points: int = 2
    decoder_ffn_dim: int = 2048
    c2f_num_blocks: int = 3
    hidden_expansion: float = 0.5
    mask_downsample_ratio: int = 4
    segmentation_head_activation_function: str = "gelu"
    decoder_activation_function: str = "relu"
    attention_bias: bool = True
    attention_dropout: float = 0.0
    projector_scale_factors: list[float] | tuple[float, ...] = (1.0,)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and list(self.architectures) not in (
            ["RfDetrModel"],
            ["RfDetrForObjectDetection"],
            ["RfDetrForInstanceSegmentation"],
        ):
            raise ValueError("Unsupported RF-DETR architecture")
        if self.decoder_layers < 1:
            raise ValueError("RF-DETR requires at least one decoder layer")
        if self.hidden_expansion != 0.5 or self.decoder_activation_function != "relu":
            raise ValueError("RF-DETR requires half-width bottlenecks and a ReLU decoder")
        if (
            self.feature_levels != 1
            or tuple(self.projector_scale_factors) != (1.0,)
            or self.num_queries > (self.backbone_config.image_size // self.backbone_config.patch_size) ** 2
        ):
            raise ValueError("RF-DETR requires one full-resolution level with enough query positions")
