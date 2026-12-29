# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class LevitConfig(ModelingConfig):
    model_type = "levit"
    hidden_sizes: list | tuple = (128, 256, 384)
    depths: list | tuple = (2, 3, 4)
    num_attention_heads: list | tuple = (4, 6, 8)
    key_dim: list | tuple = (16, 16, 16)
    attention_ratio: list | tuple = (2, 2, 2)
    mlp_ratio: list | tuple = (2, 2, 2)
    image_size: int = 224
    num_channels: int = 3
    patch_size: int = 16
    kernel_size: int = 3
    padding: int = 1
    stride: int = 2
    initializer_range: float = 0.02
    down_ops: list | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if (self.patch_size, self.kernel_size, self.padding, self.stride) != (16, 3, 1, 2) or self.image_size % 16:
            raise ValueError("LeViT expects a four-step stride-two stem")
        for values in (
            self.hidden_sizes,
            self.depths,
            self.attention_heads,
            self.key_dim,
            self.attention_ratio,
            self.mlp_ratio,
        ):
            if len(values) != 3 or min(values) < 1:
                raise ValueError("LeViT requires three positive stage dimensions")
        if tuple(self.depths[:2]) != (2, 3):
            raise ValueError("Expected LeViT-128S stage depths")
        if self.down_ops is None:
            self.down_ops = [
                ["Subsample", k, w // k, 4, 2, 2] for w, k in zip(self.hidden_sizes[:2], self.key_dim[:2])
            ]
        if len(self.down_ops) < 2 or any(op[0] != "Subsample" or op[-1] != 2 for op in self.down_ops[:2]):
            raise ValueError("Expected two stride-two subsampling transitions")
