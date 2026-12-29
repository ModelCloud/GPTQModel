# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""VibeVoice ASR checkpoint configuration."""

from math import prod

from ..configuration import ModelingConfig
from ..native.qwen2.configuration_qwen2 import Qwen2Config
from ..runtime import SubConfigSpec


class VibeVoiceAudioEncoderConfig(ModelingConfig):
    model_type = "vibevoice_acoustic_tokenizer_encoder"
    channels: int = 1
    depths: tuple[int, ...] = (3, 3, 3, 3, 3, 3, 8)
    downsampling_ratios: tuple[int, ...] = (2, 2, 4, 5, 5, 8)
    ffn_expansion: int = 4
    hidden_act: str = "gelu"
    hidden_size: int = 64
    initializer_range: float = 0.01
    kernel_size: int = 7
    layer_scale_init_value: float = 1e-6
    num_filters: int = 32
    rms_norm_eps: float = 1e-5
    vae_std: float = 0.625

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if len(self.depths) != len(self.downsampling_ratios) + 1:
            raise ValueError("VibeVoice requires one block depth per convolution stage")
        if any(stride < 1 for stride in self.downsampling_ratios):
            raise ValueError("VibeVoice downsampling ratios must be positive")

    @property
    def hop_length(self):
        return prod(self.downsampling_ratios)


class VibeVoiceAsrConfig(ModelingConfig):
    model_type = "vibevoice_asr"
    sub_configs_defaults = {
        "acoustic_tokenizer_encoder_config": SubConfigSpec(VibeVoiceAudioEncoderConfig),
        "semantic_tokenizer_encoder_config": SubConfigSpec(VibeVoiceAudioEncoderConfig, init_kwargs={"hidden_size": 128}),
        "text_config": SubConfigSpec(Qwen2Config, init_kwargs={
            "hidden_size": 3584, "intermediate_size": 18944, "num_hidden_layers": 28,
            "num_attention_heads": 28, "num_key_value_heads": 4, "vocab_size": 152064,
        }),
    }

    acoustic_tokenizer_encoder_config: VibeVoiceAudioEncoderConfig | dict | None = None
    semantic_tokenizer_encoder_config: VibeVoiceAudioEncoderConfig | dict | None = None
    text_config: Qwen2Config | dict | None = None
    acoustic_tokenizer_chunk_size: int = 1440000
    audio_bos_token_id: int = 151646
    audio_eos_token_id: int = 151647
    audio_token_id: int = 151648
    eos_token_id: int | list[int] | None = 151643
    pad_token_id: int | None = 151655
    tie_word_embeddings: bool = False

    def __init__(self, **kwargs):
        for name, spec in self.sub_configs_defaults.items():
            child = kwargs.get(name)
            if isinstance(child, dict) or child is None:
                kwargs[name] = spec.config_class.from_dict({**spec.init_kwargs, **(child or {})})
        super().__init__(**kwargs)
        first = self.acoustic_tokenizer_encoder_config
        second = self.semantic_tokenizer_encoder_config
        if first.channels != 1 or second.channels != 1 or first.hop_length != second.hop_length:
            raise ValueError("VibeVoice ASR requires mono audio encoders with a common hop length")
        if self.acoustic_tokenizer_chunk_size < first.hop_length or self.acoustic_tokenizer_chunk_size % first.hop_length:
            raise ValueError("VibeVoice ASR chunk size must be a positive multiple of the audio hop")
