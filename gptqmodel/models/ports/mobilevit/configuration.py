# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class MobileViTConfig(ModelingConfig):
    model_type = "mobilevit"
    attribute_map = {"attention_probs_dropout_prob": "attention_dropout"}
    hidden_sizes: list | tuple = (64, 80, 96)
    neck_hidden_sizes: list | tuple = (16, 16, 24, 48, 64, 80, 320)
    expand_ratio: float = 2.0
    mlp_ratio: float = 2.0
    hidden_act: str = "silu"
    num_attention_heads: int = 4
    num_channels: int = 3
    image_size: int = 256
    patch_size: int = 2
    output_stride: int = 32
    conv_kernel_size: int = 3
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-5
    qkv_bias: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.output_stride != 32 or self.hidden_act != "silu" or self.conv_kernel_size != 3:
            raise ValueError("MobileViT classification requires stride 32, SiLU and 3x3 convolutions")
        if len(self.hidden_sizes) != 3 or len(self.neck_hidden_sizes) != 7 or self.patch_size < 1:
            raise ValueError("Invalid MobileViT channel layout or patch size")
