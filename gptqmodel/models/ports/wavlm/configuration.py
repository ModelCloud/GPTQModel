# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint settings for the WavLM acoustic encoder."""

from ..wav2vec2.configuration import Wav2Vec2Config


class WavLMConfig(Wav2Vec2Config):
    model_type = "wavlm"
    num_buckets: int = 320
    max_bucket_distance: int = 800
    is_causal: bool = False
    ctc_loss_reduction: str = "mean"

    @property
    def relative_attention_num_buckets(self):
        return self.buckets

    @property
    def relative_attention_max_distance(self):
        return self.max_bucket_distance

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.buckets < 4 or self.buckets % 2 or self.max_bucket_distance <= self.buckets // 4:
            raise ValueError("Invalid WavLM relative attention bucket geometry")
        if self.is_causal:
            raise ValueError("WavLM CTC uses bidirectional acoustic attention")
