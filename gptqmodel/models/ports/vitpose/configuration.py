# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..vit.configuration import ViTConfig


class VitPoseConfig(ModelingConfig):
    model_type = "vitpose"
    backbone_config: dict | None = None
    use_simple_decoder: bool = True
    scale_factor: int = 4
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        spec = self.backbone_config or {}
        if (
            spec.get("model_type") != "vitpose_backbone"
            or spec.get("part_features", 0)
            or spec.get("num_experts", 1) != 1
            or not self.use_simple_decoder
            or self.scale_factor != 4
            or tuple(spec.get("image_size", (256, 192))) != (256, 192)
            or spec.get("patch_size", 16) != 16
            or spec.get("out_indices") != [spec.get("num_hidden_layers", 12)]
        ):
            raise ValueError("ViTPose requires a single-expert 256 by 192 backbone with simple heatmap decoder")

    def encoder_config(self):
        fields = ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "layer_norm_eps")
        config = ViTConfig(**{k: self.backbone_config[k] for k in fields if k in self.backbone_config})
        config._attn_implementation = self._attn_implementation
        return config
