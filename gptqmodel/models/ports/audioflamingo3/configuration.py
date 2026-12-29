# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the Audio Flamingo 3 acoustic encoder and Qwen2 decoder."""

from ..configuration import ModelingConfig
from ..native.qwen2.configuration_qwen2 import Qwen2Config
from ..native.voxtral.configuration_voxtral import VoxtralEncoderConfig
from ..runtime import SubConfigSpec


class AudioFlamingo3EncoderConfig(VoxtralEncoderConfig):
    model_type = "audioflamingo3_encoder"


class AudioFlamingo3Config(ModelingConfig):
    model_type = "audioflamingo3"
    sub_configs_defaults = {
        "audio_config": SubConfigSpec(AudioFlamingo3EncoderConfig),
        "text_config": SubConfigSpec(Qwen2Config),
    }
    audio_config: AudioFlamingo3EncoderConfig | dict | None = None
    text_config: Qwen2Config | dict | None = None
    audio_token_id: int = 151669
    projector_hidden_act: str = "gelu"
    projector_bias: bool = True
    tie_word_embeddings: bool = False


__all__ = ["AudioFlamingo3Config", "AudioFlamingo3EncoderConfig"]
