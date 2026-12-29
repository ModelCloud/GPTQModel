# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..vit.configuration import ViTConfig


class TimesformerConfig(ViTConfig):
    model_type = "timesformer"
    layer_norm_eps: float = 1e-6
    num_frames: int = 8
    attention_type: str = "divided_space_time"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.attention_type != "divided_space_time" or self.num_frames < 1:
            raise ValueError("TimeSformer requires divided space-time attention and a positive frame count")
