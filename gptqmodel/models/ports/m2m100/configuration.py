# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Encoder and decoder geometry for M2M100 and dense NLLB."""

from ..configuration import ModelingConfig
from ..speech_to_text.configuration import FairseqStackConfig


class M2M100StackConfig(FairseqStackConfig):
    model_type = "m2m_100_stack"


class M2M100Config(ModelingConfig):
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
        common = {
            "hidden_size": self.hidden_size, "vocab_size": self.vocab, "activation_function": self.activation_function,
            "dropout": self.dropout, "attention_dropout": self.attention_dropout, "activation_dropout": self.activation_dropout,
            "init_std": self.init_std, "scale_embedding": self.scale_embedding, "pad_token_id": self.pad_token_id,
            "use_cache": self.use_cache, "max_position_embeddings": self.max_position_embeddings,
        }
        self.encoder = M2M100StackConfig(
            **common, intermediate_size=self.encoder_ffn_dim, num_hidden_layers=self.layers_hidden,
            num_attention_heads=self.attention_heads, layerdrop=self.encoder_layerdrop,
        )
        self.decoder = M2M100StackConfig(
            **common, intermediate_size=self.decoder_ffn_dim, num_hidden_layers=self.decoder_layers,
            num_attention_heads=self.decoder_attention_heads, layerdrop=self.decoder_layerdrop, is_causal=True,
        )

    def to_dict(self):
        result = super().to_dict()
        result.pop("encoder", None)
        result.pop("decoder", None)
        return result
