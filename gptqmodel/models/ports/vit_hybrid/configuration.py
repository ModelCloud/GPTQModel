# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the fixed-stride BiT profile used by the hybrid ViT encoder."""

from ..vit.configuration import ViTConfig


class ViTHybridConfig(ViTConfig):
    model_type = "vit-hybrid"
    image_size: int = 384
    patch_size: int = 1
    backbone_config: dict | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and self.architectures not in (["ViTHybridForImageClassification"], ["ViTHybridModel"]):
            raise ValueError("ViT Hybrid supports image classification and feature extraction")
        spec = {
            "model_type": "bit", "layer_type": "bottleneck", "num_channels": self.channels,
            "embedding_size": 64, "num_groups": 32, "hidden_act": "relu", "depths": [3, 4, 9],
            "hidden_sizes": [256, 512, 1024, 2048], "width_factor": 1,
            "embedding_dynamic_padding": True, "global_padding": "SAME", "output_stride": 32,
            "out_features": ["stage3"],
        }
        if self.backbone_config is not None:
            for name, default in spec.items():
                if name in {"embedding_size", "num_groups", "depths", "hidden_sizes"}:
                    continue
                if self.backbone_config.get(name, default) != default:
                    raise ValueError(f"ViT Hybrid requires BiT {name}={default!r}")
            spec.update(self.backbone_config)
        self.backbone_config = spec
        if self.patch_size != 1 or self.image_size % 16:
            raise ValueError("ViT Hybrid requires unit patches and an image size divisible by 16")
        if len(spec["depths"]) != 3 or min(spec["depths"]) < 1 or len(spec["hidden_sizes"]) < 3:
            raise ValueError("ViT Hybrid requires three non-empty BiT stages")
        groups = spec["num_groups"]
        stem = spec["embedding_size"]
        if groups < 1 or stem < 2 or stem % groups or any(
            width < 8 or width % (4 * groups) for width in spec["hidden_sizes"][:3]
        ):
            raise ValueError("BiT groups must divide the stem and each bottleneck width")
