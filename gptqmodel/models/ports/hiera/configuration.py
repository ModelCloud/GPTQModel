# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


TINY_DEPTHS = (1, 2, 7, 2)


class HieraConfig(ModelingConfig):
    model_type = "hiera"
    depths: list | tuple = TINY_DEPTHS
    embed_dim: int = 96
    embed_dim_multiplier: float = 2.0
    num_heads: list | tuple = (1, 2, 4, 8)
    num_channels: int = 3
    num_query_pool: int = 3
    query_stride: list | tuple = (2, 2)
    masked_unit_size: list | tuple = (8, 8)
    masked_unit_attention: list | tuple = (True, True, False, False)
    image_size: list | tuple = (224, 224)
    patch_size: list | tuple = (7, 7)
    patch_stride: list | tuple = (4, 4)
    patch_padding: list | tuple = (3, 3)
    layer_norm_eps: float = 1e-6
    mlp_ratio: float = 4.0
    hidden_act: str = "gelu"
    initializer_range: float = 0.02
    use_separate_position_embedding: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and "HieraForImageClassification" not in self.architectures:
            raise ValueError("Hiera requires an image classification checkpoint")
        if tuple(self.depths) != TINY_DEPTHS or self.embed_dim_multiplier != 2:
            raise ValueError("Hiera Tiny requires depths 1, 2, 7, 2 and doubling stage widths")
        if len(self.heads) != 4 or min(self.heads) < 1 or self.embed_dim < 1 or any(
            (self.embed_dim << i) % heads for i, heads in enumerate(self.heads)
        ):
            raise ValueError("Hiera stage widths must be divisible by the attention head counts")
        if (self.num_query_pool != 3 or tuple(self.query_stride) != (2, 2)
                or tuple(self.masked_unit_size) != (8, 8) or len(self.masked_unit_attention) != 4):
            raise ValueError("Hiera Tiny requires three 2x2 pooling steps per 8x8 mask unit")
        if self.use_separate_position_embedding or self.hidden_act != "gelu":
            raise ValueError("Hiera Tiny requires joint position embeddings and GELU")
        sizes = (self.image_size, self.patch_size, self.patch_stride, self.patch_padding)
        if any(len(pair) != 2 for pair in sizes) or min(self.patch_stride) < 1 or min(self.patch_size) < 1:
            raise ValueError("Invalid Hiera patch geometry")
        if any(n < 1 or n % 8 for n in self.grid_size):
            raise ValueError("Hiera patch grid must contain complete mask units")
        self.hidden_size = self.embed_dim << 3

    @property
    def grid_size(self):
        return tuple((n + 2 * pad - kernel) // step + 1 for n, pad, kernel, step in zip(
            self.image_size, self.patch_padding, self.patch_size, self.patch_stride
        ))
