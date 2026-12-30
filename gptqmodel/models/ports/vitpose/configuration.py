# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..vit.configuration import ViTConfig


class PoseEncoderConfig(ViTConfig):
    experts: int = 1
    part_features: int = 0


class VitPoseConfig(ModelingConfig):
    model_type = "vitpose"
    backbone_config: dict | None = None
    use_simple_decoder: bool = True
    scale_factor: int = 4
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        spec = self.backbone_config or {}
        experts = spec.get("num_experts", 1)
        part = spec.get("part_features", 0)
        shared = (experts, part) == (1, 0)
        routed = experts == 6 and isinstance(part, int) and 0 < part < spec.get("hidden_size", 768)
        if (
            spec.get("model_type") != "vitpose_backbone"
            or not (shared or (routed and not self.use_simple_decoder))
            or self.scale_factor != 4
            or tuple(spec.get("image_size", (256, 192))) != (256, 192)
            or spec.get("patch_size", 16) not in (16, [16, 16])
            or spec.get("out_indices") != [spec.get("num_hidden_layers", 12)]
        ):
            raise ValueError("ViTPose requires a 256 by 192 backbone with one shared MLP or six dataset experts")

    def encoder_config(self):
        fields = ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "layer_norm_eps")
        spec = self.backbone_config
        args = {k: spec[k] for k in fields if k in spec}
        args.setdefault("intermediate_size", spec.get("hidden_size", 768) * spec.get("mlp_ratio", 4))
        config = PoseEncoderConfig(
            experts=spec.get("num_experts", 1), part_features=spec.get("part_features", 0), **args
        )
        config._attn_implementation = self._attn_implementation
        return config
