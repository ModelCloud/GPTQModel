# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..audioflamingo3.configuration import AudioFlamingo3Config


class MusicFlamingoConfig(AudioFlamingo3Config):
    model_type = "musicflamingo"
    _subconfig_type_aliases = {"audio_config": {"musicflamingo_encoder": "audioflamingo3_encoder"}}
    audio_token_id: int = 151667
    audio_bos_token_id: int = 151670
    audio_eos_token_id: int = 151671
    audio_frame_step: float = 0.01
    head_dim: int | None = None
    max_position_embeddings: int = 1200
    default_theta = 1200.0
    rope_parameters: dict | None = None

    def __post_init__(self, **kwargs):
        self.rope_parameters = {
            "rope_type": "default", "rope_theta": self.default_theta, "partial_rotary_factor": 0.2,
            **(self.rope_parameters or {}),
        }
        super().__post_init__(**kwargs)
        if self.head_dim is None:
            self.head_dim = self.audio_config.hidden_size
        axis_width = int(self.head_dim * self.rope_parameters["partial_rotary_factor"])
        paired_width = 4 * ((axis_width + 1) // 2)
        if self.rope_parameters["rope_type"] != "default" or not 0 < paired_width <= self.audio_config.hidden_size:
            raise ValueError("Music Flamingo requires two default rotary axes fitting the audio encoder width")
        if self.audio_frame_step <= 0 or self.max_position_embeddings <= 0 or self.rope_parameters["rope_theta"] <= 0:
            raise ValueError("Music Flamingo rotary lengths, frame step and frequency base must be positive")
