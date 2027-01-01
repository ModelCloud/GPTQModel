# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class VitPoseBackboneConfig(ModelingConfig):
    model_type = "vitpose_backbone"
    attribute_map = {"attention_probs_dropout_prob": "attention_dropout"}
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int | None = None
    mlp_ratio: int = 4
    hidden_act: str = "gelu"
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    qkv_bias: bool = True
    image_size: tuple | list = (256, 192)
    patch_size: int | tuple | list = 16
    num_channels: int = 3
    num_experts: int = 1
    part_features: int = 0
    out_indices: list | None = None
    out_features: list | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.intermediate_size is None:
            self.intermediate_size = int(self.hidden_size * self.mlp_ratio)
        if self.attn_heads < 1 or self.hidden_size % self.attn_heads:
            raise ValueError("ViTPose attention heads must divide hidden size")
        if (
            self.channels != 3 or tuple(self.image_size) != (256, 192)
            or self.layers_hidden < 1 or self.intermediate_size < 1
            or not isinstance(self.part_features, int)
            or self.patch_size not in (16, (16, 16), [16, 16])
            or self.out_indices not in (None, [-1], [self.layers_hidden])
            or self.out_features not in (None, [f"stage{self.layers_hidden}"])
            or not (
                (self.experts, self.part_features) == (1, 0)
                or (self.experts == 6 and 0 < self.part_features < self.hidden_size)
            )
        ):
            raise ValueError("ViTPose requires the final 256 by 192 stage with one shared MLP or six dataset experts")


class VitPoseConfig(ModelingConfig):
    model_type = "vitpose"
    backbone_config: dict | VitPoseBackboneConfig | None = None
    use_simple_decoder: bool = True
    scale_factor: int = 4
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if isinstance(self.backbone_config, dict):
            if self.backbone_config.get("model_type") != "vitpose_backbone":
                raise ValueError("ViTPose requires a vitpose_backbone configuration")
            self.backbone_config = VitPoseBackboneConfig(**self.backbone_config)
        if (
            self.backbone_config is None or self.scale_factor != 4
            or self.backbone_config.experts != (1 if self.use_simple_decoder else 6)
        ):
            raise ValueError("ViTPose requires one shared MLP for the simple head or six experts for the classic head")

    def encoder_config(self):
        config = self.backbone_config
        config.resolved_attn = self.resolved_attn
        return config
