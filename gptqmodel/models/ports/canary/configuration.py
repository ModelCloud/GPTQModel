# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Canary's FastConformer encoder and prompted text decoder configuration."""

from ..configuration import ModelingConfig
from ..native.parakeet.configuration_parakeet import ParakeetEncoderConfig


class CanaryDecoderConfig(ModelingConfig):
    model_type = "canary_decoder"

    vocab_size: int = 16384
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    hidden_act: str = "relu"
    max_position_embeddings: int = 1024
    initializer_range: float = 0.02
    attention_bias: bool = True
    attention_dropout: float = 0.0
    is_encoder_decoder: bool = True
    use_cache: bool = True
    pad_token_id: int | None = 2
    bos_token_id: int | None = 4
    eos_token_id: int | None = 3

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.attention_heads < 1 or self.hidden_size < 4 or self.hidden_size % 2:
            raise ValueError("Canary needs positive attention heads and an even decoder width of at least four")
        if self.hidden_size % self.attention_heads:
            raise ValueError("Canary decoder width must be divisible by its attention head count")
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.attention_heads
        if self.key_value_heads is None:
            self.key_value_heads = self.attention_heads
        if self.key_value_heads < 1 or self.attention_heads % self.key_value_heads:
            raise ValueError("Canary query heads must be a multiple of its key/value heads")
        if self.head_dim < 1 or self.max_position_embeddings < 1:
            raise ValueError("Canary needs positive head width and position count")


class CanaryConfig(ModelingConfig):
    model_type = "canary"
    sub_configs_defaults = {"encoder_config": ParakeetEncoderConfig, "decoder_config": CanaryDecoderConfig}

    encoder_config: dict | ParakeetEncoderConfig | None = None
    decoder_config: dict | CanaryDecoderConfig | None = None
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    use_cache: bool = True
    initializer_range: float = 0.02
    vocab_size: int = 16384
    pad_token_id: int | None = 2
    bos_token_id: int | None = 4
    eos_token_id: int | None = 3
    decoder_start_token_id: int | None = 7

    def __post_init__(self, **kwargs):
        if self.encoder_config is None:
            self.encoder_config = ParakeetEncoderConfig(
                num_hidden_layers=32, num_mel_bins=128, scale_input=False, layerdrop=0.0,
            )
        super().__post_init__(**kwargs)
        if self.encoder_config.hidden_size != self.decoder_config.hidden_size:
            raise ValueError("Canary encoder and decoder widths must match for cross-attention")
        if self.vocab != self.decoder_config.vocab:
            raise ValueError("Canary top-level and decoder vocabulary sizes must match")

    def get_text_config(self, *args, **kwargs):
        return self.decoder_config
