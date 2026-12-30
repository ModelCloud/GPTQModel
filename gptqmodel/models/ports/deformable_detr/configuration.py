# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..detr.configuration import DetrConfig


class DeformableDetrConfig(DetrConfig):
    model_type = "deformable_detr"
    attribute_map = {
        **DetrConfig.attribute_map,
        "encoder_sampling_points": "encoder_n_points",
        "decoder_sampling_points": "decoder_n_points",
    }
    num_queries: int = 300
    intermediate_size: int = 1024
    decoder_ffn_dim: int = 1024
    num_feature_levels: int = 4
    encoder_n_points: int = 4
    decoder_n_points: int = 4
    two_stage: bool = False
    with_box_refine: bool = False

    @property
    def decoder_cross_attention_heads(self):
        return self.decoder_attention_heads

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.two_stage or self.with_box_refine or self.feature_levels != 4:
            raise ValueError("Expected four-level single-stage Deformable DETR without box refinement")
        if self.hidden_size % 32 or min(self.encoder_sampling_points, self.decoder_sampling_points) < 1:
            raise ValueError("Expected a multiple of 32 channels and positive sample counts")
