# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the Voxtral Realtime speech and text towers."""

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec


class VoxtralRealtimeEncoderConfig(ModelingConfig):
    model_type = "voxtral_realtime_encoder"
    hidden_size: int = 1280
    intermediate_size: int = 5120
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int = 64
    num_mel_bins: int = 128
    max_position_embeddings: int = 1500
    sliding_window: int | None = 750
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    rope_parameters: dict | None = None
    hidden_act: str = "silu"


class VoxtralRealtimeTextConfig(ModelingConfig):
    model_type = "voxtral_realtime_text"
    vocab_size: int = 131072
    hidden_size: int = 3072
    intermediate_size: int = 9216
    num_hidden_layers: int = 26
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 131072
    sliding_window: int | None = 8192
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    rope_parameters: dict | None = None
    hidden_act: str = "silu"
    tie_word_embeddings: bool = True
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int = 1
    eos_token_id: int = 2


class VoxtralRealtimeConfig(ModelingConfig):
    model_type = "voxtral_realtime"
    sub_configs_defaults = {
        "audio_config": SubConfigSpec(VoxtralRealtimeEncoderConfig),
        "text_config": SubConfigSpec(VoxtralRealtimeTextConfig),
    }
    audio_config: VoxtralRealtimeEncoderConfig | dict | None = None
    text_config: VoxtralRealtimeTextConfig | dict | None = None
    audio_length_per_tok: int = 8
    downsample_factor: int = 4
    default_num_delay_tokens: int = 6
    projector_hidden_act: str = "gelu"
    tie_word_embeddings: bool = True
    use_cache: bool = True
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 11

    def __init__(self, **kwargs):
        for key, family in (("audio_config", VoxtralRealtimeEncoderConfig), ("text_config", VoxtralRealtimeTextConfig)):
            nested = kwargs.get(key)
            if nested is None or isinstance(nested, dict):
                fields = dict(nested or {})
                fields.setdefault("rope_parameters", {"rope_type": "default", "rope_theta": 1_000_000.0})
                kwargs[key] = family.from_dict(fields)
        super().__init__(**kwargs)
        if self.audio_length_per_tok != 2 * self.downsample_factor:
            raise ValueError("Voxtral Realtime needs two mel frames per subsampled audio frame")
        if self.text_config.hidden_size % 2:
            raise ValueError("The Voxtral Realtime delay embedding needs an even text width")
