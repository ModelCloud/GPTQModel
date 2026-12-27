# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint settings for Data2Vec Audio CTC."""

from ..wav2vec2.configuration import Wav2Vec2Config


class Data2VecAudioConfig(Wav2Vec2Config):
    model_type = "data2vec-audio"
    attribute_map = {
        **Wav2Vec2Config.attribute_map,
        "position_depth": "num_conv_pos_embeddings",
        "position_kernel": "conv_pos_kernel_size",
    }

    feat_extract_norm: str = "layer"
    num_conv_pos_embeddings: int = 5
    conv_pos_kernel_size: int = 19

    @property
    def feature_norm_eps(self):
        return 1e-5

    def __post_init__(self, **kwargs):
        # Older checkpoints carry these settings from Wav2Vec2. Data2Vec Audio
        # always uses channel-last frontend norms and post-norm attention blocks.
        self.feat_extract_norm = "layer"
        self.feat_proj_layer_norm = True
        self.do_stable_layer_norm = False
        super().__post_init__(**kwargs)
        if self.position_depth < 1 or self.position_kernel < 1:
            raise ValueError("Data2Vec Audio requires positive positional convolution depth and width")
