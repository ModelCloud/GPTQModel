# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Encoder and decoder geometry for M2M100 and dense NLLB."""

from ..speech_to_text.configuration import FairseqEncoderDecoderConfig, FairseqStackConfig


class M2M100StackConfig(FairseqStackConfig):
    model_type = "m2m_100_stack"


class M2M100Config(FairseqEncoderDecoderConfig):
    model_type = "m2m_100"
    attribute_map = {"hidden_size": "d_model", "num_hidden_layers": "encoder_layers",
                     "num_attention_heads": "encoder_attention_heads"}
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    use_cache: bool = True
    d_model: int = 1024
    vocab_size: int = 128112
    encoder_layers: int = 12
    decoder_layers: int = 12
    encoder_attention_heads: int = 16
    decoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096
    decoder_ffn_dim: int = 4096
    activation_function: str = "relu"
    dropout: float | int = 0.1
    attention_dropout: float | int = 0.1
    activation_dropout: float | int = 0.0
    encoder_layerdrop: float | int = 0.0
    decoder_layerdrop: float | int = 0.0
    init_std: float = 0.02
    scale_embedding: bool = True
    max_position_embeddings: int = 1024
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int | list[int] = 2
    decoder_start_token_id: int = 2
    forced_eos_token_id: int | list[int] | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.hidden_size < 4:
            raise ValueError("M2M100 sinusoidal positions require a model width of at least four")
        self.encoder = M2M100StackConfig.from_parent(self)
        self.decoder = M2M100StackConfig.from_parent(self, decoder=True)
