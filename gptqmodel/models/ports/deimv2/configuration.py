# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..d_fine.configuration import DFineConfig


class Deimv2Config(DFineConfig):
    model_type = "deimv2"
    decoder_activation_function: str = "silu"
    encoder_type: str = "hybrid"
    encoder_fuse_op: str = "sum"
    encoder_has_trailing_conv: bool = True
    share_bbox_head: bool = False
    use_gateway: bool = True

    def __post_init__(self, **kwargs):
        if (self.num_feature_levels != 2 or self.encoder_type != "hybrid" or self.encoder_fuse_op != "sum"
                or not self.encoder_has_trailing_conv or not self.use_gateway or self.share_bbox_head
                or self.decoder_activation_function != "silu" or self.decoder_ffn_dim % 2):
            raise ValueError("DEIMv2 supports the Nano HGNetV2 hybrid layout with separate box heads and gated updates")
        super().__post_init__(**kwargs)
