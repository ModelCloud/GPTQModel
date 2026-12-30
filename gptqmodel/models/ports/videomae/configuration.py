# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..vit.configuration import ViTConfig


class VideoMAEConfig(ViTConfig):
    model_type = "videomae"
    layer_norm_eps: float = 1e-12
    num_frames: int = 16
    tubelet_size: int = 2
    use_mean_pooling: bool = True
    decoder_hidden_size: int = 384
    decoder_intermediate_size: int = 1536
    decoder_num_attention_heads: int = 6
    decoder_num_hidden_layers: int = 4
    norm_pix_loss: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.tubelet_size < 1 or self.num_frames < 1 or self.num_frames % self.tubelet_size:
            raise ValueError("VideoMAE requires complete temporal tubelets")
        if not self.use_mean_pooling and self.architectures == ["VideoMAEForVideoClassification"]:
            raise ValueError("VideoMAE classification requires a mean-pooling checkpoint")
