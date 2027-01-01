# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class ViTConfig(ModelingConfig):
    model_type = "vit"
    attribute_map = {"attention_probs_dropout_prob": "attention_dropout"}
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.0
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    image_size: int = 224
    patch_size: int = 16
    encoder_stride: int = 16
    num_channels: int = 3
    qkv_bias: bool = True
    use_mask_token = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.patch_size < 1 or self.image_size < self.patch_size or self.image_size % self.patch_size:
            raise ValueError("ViT requires an image size divisible by the patch size")
        if self.attn_heads < 1 or self.hidden_size % self.attn_heads:
            raise ValueError("ViT attention heads must divide hidden size")
