# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig


class CvtConfig(ModelingConfig):
    model_type = "cvt"
    num_channels: int = 3
    image_size: int = 224
    embed_dim: list | tuple = (64, 192, 384)
    num_heads: list | tuple = (1, 3, 6)
    depth: list | tuple = (1, 2, 10)
    patch_sizes: list | tuple = (7, 3, 3)
    patch_stride: list | tuple = (4, 2, 2)
    patch_padding: list | tuple = (2, 1, 1)
    mlp_ratio: list | tuple = (4, 4, 4)
    kernel_qkv: list | tuple = (3, 3, 3)
    padding_q: list | tuple = (1, 1, 1)
    padding_kv: list | tuple = (1, 1, 1)
    stride_q: list | tuple = (1, 1, 1)
    stride_kv: list | tuple = (2, 2, 2)
    cls_token: list | tuple = (False, False, True)
    qkv_bias: list | tuple = (True, True, True)
    qkv_projection_method: list | tuple = ("dw_bn", "dw_bn", "dw_bn")
    initializer_range: float = 0.02
    # The checkpoint metadata records 1e-12, but released outputs use the PyTorch LayerNorm default.
    layer_norm_eps: float = 1e-12

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if tuple(self.cls_token) != (False, False, True) or tuple(self.stride_q) != (1, 1, 1):
            raise ValueError("CvT requires three stages with a final class token and unit query stride")
        if tuple(self.qkv_projection_method) != ("dw_bn",) * 3 or tuple(self.qkv_bias) != (True,) * 3:
            raise ValueError("CvT requires depthwise projections and biased QKV weights")
        dimensions = (self.embed_dim, self.num_heads, self.depth, self.patch_sizes, self.patch_stride,
                      self.mlp_ratio, self.kernel_qkv, self.stride_kv)
        if any(len(values) != 3 or min(values) <= 0 for values in dimensions):
            raise ValueError("CvT requires three stages with positive dimensions")
        if any(len(values) != 3 or min(values) < 0 for values in (self.padding_q, self.padding_kv, self.patch_padding)):
            raise ValueError("CvT requires nonnegative per-stage padding")
        if any(k != 2 * p + 1 for k, p in zip(self.kernel_qkv, self.padding_q, strict=True)):
            raise ValueError("CvT query convolutions must preserve the grid")
        if any(w % h for w, h in zip(self.embed_dim, self.num_heads, strict=True)):
            raise ValueError("CvT stage widths must be divisible by their attention head counts")
