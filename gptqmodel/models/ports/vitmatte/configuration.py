# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class VitMatteConfig(ModelingConfig):
    model_type = "vitmatte"
    backbone_config: dict | None = None
    hidden_size: int = 384
    convstream_hidden_sizes: list | tuple = (48, 96, 192)
    fusion_hidden_sizes: list | tuple = (256, 128, 64, 32)
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        b = self.backbone_config or {}
        if (
            b.get("model_type") != "vitdet"
            or b.get("num_channels") != 4
            or b.get("hidden_size") != self.hidden_size
            or b.get("patch_size", 16) != 16
            or b.get("num_hidden_layers", 12) != 12
            or not b.get("use_relative_position_embeddings")
            or b.get("num_attention_heads", 0) < 1
            or self.hidden_size % b["num_attention_heads"]
            or b.get("window_size", 0) < 1
            or b.get("image_size", 0) < 16
            or b.get("pretrain_image_size", 224) != 224
            or not b.get("use_absolute_position_embeddings", True)
            or not b.get("qkv_bias", True)
            or b.get("mlp_ratio", 4) != 4
            or b.get("out_indices") != [12]
            or "window_block_indices" not in b
            or "residual_block_indices" not in b
            or len(self.convstream_hidden_sizes) != 3
            or len(self.fusion_hidden_sizes) != 4
        ):
            raise ValueError("ViTMatte requires a four-channel stride-16 ViTDet backbone with 12 layers")
