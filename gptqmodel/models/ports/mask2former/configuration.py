# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec
from ..swin.configuration import SwinConfig


class Mask2FormerConfig(ModelingConfig):
    model_type = "mask2former"
    attribute_map = {
        "hidden_dim": "hidden_size",
        "encoder_feedforward_dim": "encoder_intermediate_size",
        "dim_feedforward": "intermediate_size",
    }
    sub_configs_defaults = {"backbone_config": SubConfigSpec(SwinConfig)}
    backbone_config: SwinConfig | dict | None = None
    hidden_size: int = 256
    encoder_intermediate_size: int = 1024
    intermediate_size: int = 2048
    num_attention_heads: int = 8
    feature_size: int = 256
    mask_feature_size: int = 256
    num_queries: int = 100
    encoder_layers: int = 6
    decoder_layers: int = 10
    activation_function: str = "relu"
    dropout: float = 0.0
    activation_dropout: float = 0.0
    scale_queries: bool = False
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    feature_levels: int = 3
    encoder_sampling_points: int = 4
    pre_norm: bool = False
    enforce_input_projection: bool = False
    common_stride: int = 4
    feature_strides: list | tuple = (4, 8, 16, 32)

    @property
    def encoder_attention_heads(self):
        return self.attention_heads

    def __post_init__(self, **kwargs):
        if isinstance(self.backbone_config, dict):
            if self.backbone_config.get("model_type", "swin") != "swin":
                raise ValueError("Mask2Former requires Swin")
            self.backbone_config = SwinConfig.from_dict(self.backbone_config)
        if self.backbone_config is None:
            self.backbone_config = SwinConfig()
        super().__post_init__(**kwargs)
        if (
            self.feature_size != self.hidden_size
            or self.feature_size % 32
            or self.pre_norm
            or self.enforce_input_projection
        ):
            raise ValueError("Expected matched, group-normalized Mask2Former widths and post-normalized queries")
        if tuple(self.feature_strides) != (4, 8, 16, 32) or self.common_stride != 4 or self.feature_levels != 3:
            raise ValueError("Expected three attention scales above the stride-four mask grid")
        if (
            min(
                self.hidden_size,
                self.mask_feature_size,
                self.encoder_layers,
                self.decoder_layers - 1,
                self.num_queries,
                self.attention_heads,
            )
            < 1
            or self.hidden_size % self.attention_heads
        ):
            raise ValueError("Invalid Mask2Former dimensions")
