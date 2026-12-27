# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configuration for Granite Speech."""

from ..configuration import ModelingConfig
from ..native.granite.configuration_granite import GraniteConfig
from ..runtime import SubConfigSpec


class GraniteSpeechEncoderConfig(ModelingConfig):
    model_type = "granite_speech_encoder"
    input_dim: int = 160
    hidden_dim: int = 1024
    num_layers: int = 10
    num_heads: int = 8
    dim_head: int = 128
    feedforward_mult: int = 4
    output_dim: int = 42
    context_size: int = 200
    max_pos_emb: int = 512
    conv_kernel_size: int = 15
    conv_expansion_factor: int = 2
    dropout: float = 0.1


class GraniteSpeechProjectorConfig(ModelingConfig):
    model_type = "blip_2_qformer"
    hidden_size: int = 1024
    encoder_hidden_size: int = 1024
    num_attention_heads: int = 16
    intermediate_size: int = 4096
    num_hidden_layers: int = 2
    cross_attention_frequency: int = 1
    layer_norm_eps: float = 1e-12
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1


class GraniteSpeechConfig(ModelingConfig):
    model_type = "granite_speech"
    sub_configs_defaults = {
        "audio_config": SubConfigSpec(GraniteSpeechEncoderConfig),
        "projector_config": SubConfigSpec(GraniteSpeechProjectorConfig),
        "text_config": SubConfigSpec(GraniteConfig),
    }
    audio_config: GraniteSpeechEncoderConfig | dict | None = None
    projector_config: GraniteSpeechProjectorConfig | dict | None = None
    text_config: GraniteConfig | dict | None = None
    audio_token_id: int = 49155
    window_size: int = 15
    downsample_rate: int = 5
    has_lora_adapter: bool = True
    adapter_rank: int = 64
    adapter_alpha: float = 32.0
    speech_adapter_embedded: bool = False
    tie_word_embeddings: bool = True

    def __init__(self, encoder_config=None, audio_config=None, projector_config=None, text_config=None,
                 audio_token_index=None, **kwargs):
        if audio_token_index is not None:
            kwargs.setdefault("audio_token_id", audio_token_index)
        audio_config = audio_config if audio_config is not None else encoder_config
        for key, settings, kind in (
            ("audio_config", audio_config, GraniteSpeechEncoderConfig),
            ("projector_config", projector_config, GraniteSpeechProjectorConfig),
            ("text_config", text_config, GraniteConfig),
        ):
            kwargs[key] = settings if isinstance(settings, kind) else kind.from_dict(settings or {})
        super().__init__(**kwargs)
        if not 0 < self.downsample_rate <= self.window_size:
            raise ValueError("Invalid Granite Speech projector window or downsampling rate")
        self.text_config.speech_adapter_rank = self.adapter_rank if self.has_lora_adapter else 0
        self.text_config.speech_adapter_alpha = self.adapter_alpha
