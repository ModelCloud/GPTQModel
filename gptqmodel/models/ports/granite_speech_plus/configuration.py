# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve Granite Speech Plus encoder taps and projector width."""

from ..granite_speech.configuration import (
    GraniteSpeechConfig,
    GraniteSpeechEncoderConfig,
    GraniteSpeechProjectorConfig,
)
from ..runtime import SubConfigSpec


class GraniteSpeechPlusEncoderConfig(GraniteSpeechEncoderConfig):
    model_type = "granite_speech_plus_encoder"
    cat_hidden_layers: list[int] | None = None

    @property
    def encoder_feature_layers(self):
        return tuple(self.cat_hidden_layers)

    def __init__(self, cat_hidden_layers=None, **kwargs):
        super().__init__(**kwargs)
        self.cat_hidden_layers = sorted(set(cat_hidden_layers or ()))
        if any(index < 0 or index >= self.layers for index in self.cat_hidden_layers):
            raise ValueError("Granite Speech Plus feature layers must index encoder blocks")


class GraniteSpeechPlusConfig(GraniteSpeechConfig):
    model_type = "granite_speech_plus"
    sub_configs_defaults = {
        **GraniteSpeechConfig.sub_configs_defaults,
        "audio_config": SubConfigSpec(GraniteSpeechPlusEncoderConfig),
    }
    has_lora_adapter: bool = False

    def __init__(self, encoder_config=None, audio_config=None, projector_config=None, **kwargs):
        encoder = audio_config if audio_config is not None else encoder_config
        if encoder is None:
            encoder = {"num_layers": 16, "output_dim": 348, "cat_hidden_layers": [3]}
        if isinstance(encoder, dict):
            encoder = GraniteSpeechPlusEncoderConfig.from_dict(encoder)
        width = encoder.hidden_dim * (len(encoder.encoder_feature_layers) + 1)
        if not isinstance(projector_config, GraniteSpeechProjectorConfig):
            projector_config = GraniteSpeechProjectorConfig.from_dict(
                {"encoder_hidden_size": width, **(projector_config or {})}
            )
        if projector_config.encoder_hidden_size != width:
            raise ValueError("Granite Speech Plus projector width must match the concatenated encoder features")
        kwargs.setdefault("has_lora_adapter", False)
        super().__init__(audio_config=encoder, projector_config=projector_config, **kwargs)
