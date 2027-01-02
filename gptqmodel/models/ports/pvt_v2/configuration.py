# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..segformer.configuration import SegformerConfig


class PvtV2Config(SegformerConfig):
    model_type = "pvt_v2"
    layer_norm_eps: float = 1e-6
    mlp_ratios: tuple | list = (8, 8, 4, 4)
    linear_attention: bool = False
    qkv_bias: bool = True
    out_features: list | tuple | None = None
    out_indices: list | tuple | None = None

    @property
    def encoder_norm_eps(self):
        return self.layer_norm_eps

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.linear_attention or not self.qkv_bias:
            raise ValueError("PVTv2 requires spatial reduction attention with QKV bias")
