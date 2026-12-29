# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FSMT checkpoint dimensions and source/target vocabulary settings."""

from ..configuration import ModelingConfig


class FSMTConfig(ModelingConfig):
    model_type = "fsmt"
    attribute_map = {
        "vocab_size": "src_vocab_size",
        "hidden_size": "d_model",
        "num_hidden_layers": "decoder_layers",
        "num_attention_heads": "decoder_attention_heads",
    }

    src_vocab_size: int = 42024
    tgt_vocab_size: int = 42024
    langs: list[str] | tuple[str, str] = ("en", "de")
    d_model: int = 1024
    encoder_layers: int = 12
    decoder_layers: int = 12
    encoder_attention_heads: int = 16
    decoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096
    decoder_ffn_dim: int = 4096
    encoder_layerdrop: float = 0.0
    decoder_layerdrop: float = 0.0
    activation_function: str = "relu"
    activation_dropout: float = 0.0
    attention_dropout: float = 0.0
    dropout: float = 0.1
    init_std: float = 0.02
    max_position_embeddings: int = 1024
    scale_embedding: bool = True
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = False
    use_cache: bool = True
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2
    decoder_start_token_id: int = 2
    forced_eos_token_id: int | None = 2
    max_length: int = 200
    num_beams: int = 5
    length_penalty: float = 1.0
    early_stopping: bool = False

    def __post_init__(self, **kwargs):
        kwargs.pop("decoder", None)
        super().__post_init__(**kwargs)
        if self.tie_word_embeddings and self.vocab != self.tgt_vocab_size:
            raise ValueError("Tied FSMT embeddings require equally sized source and target vocabularies")
        if self.hidden_size < 4:
            raise ValueError("FSMT sinusoidal positions require a width of at least four")
