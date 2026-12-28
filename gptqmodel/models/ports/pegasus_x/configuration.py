# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint geometry for the Pegasus-X encoder and attention blocks."""

from ..configuration import ModelingConfig
from ..speech_to_text.configuration import FairseqStackConfig


class PegasusXConfig(ModelingConfig):
    model_type = "pegasus_x"
    attribute_map = {
        "d_model": "hidden_size",
        "num_hidden_layers": "encoder_layers",
        "num_attention_heads": "encoder_attention_heads",
    }
    hidden_size: int = 1024
    vocab_size: int = 96103
    max_position_embeddings: int = 16384
    encoder_layers: int = 16
    encoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096
    decoder_layers: int = 16
    decoder_attention_heads: int = 16
    decoder_ffn_dim: int = 4096
    encoder_layerdrop: float = 0.0
    decoder_layerdrop: float = 0.0
    activation_function: str = "gelu"
    dropout: float = 0.1
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    init_std: float = 0.02
    scale_embedding: bool = True
    num_global_tokens: int = 32
    block_size: int = 512
    stagger_local_blocks: bool = True
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    use_cache: bool = True
    decoder_start_token_id: int = 0
    pad_token_id: int = 0
    eos_token_id: int | list[int] = 1
    forced_eos_token_id: int | list[int] | None = 1

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if (
            self.hidden_size < 4 or self.hidden_size % 2
            or min(self.attention_heads, self.decoder_attention_heads) <= 0
            or self.hidden_size % self.attention_heads or self.hidden_size % self.decoder_attention_heads
        ):
            raise ValueError("Pegasus-X attention heads must divide an even hidden width of at least four")
        if self.global_tokens <= 0 or self.block_size <= 0 or (self.stagger_local_blocks and self.block_size % 2):
            raise ValueError("Pegasus-X requires global tokens and a positive block size, even when staggering")

        common = {
            "hidden_size": self.hidden_size, "vocab_size": self.vocab, "scale_embedding": self.scale_embedding,
            "max_position_embeddings": self.max_position_embeddings, "pad_token_id": self.pad_token_id,
            "init_std": self.init_std, "dropout": self.dropout, "attention_dropout": self.attention_dropout,
            "activation_dropout": self.activation_dropout, "activation_function": self.activation_function,
            "use_cache": self.use_cache, "attn_implementation": self._attn_implementation,
        }
        self.encoder = FairseqStackConfig(
            **common, num_hidden_layers=self.layers_hidden, num_attention_heads=self.attention_heads,
            intermediate_size=self.encoder_ffn_dim, layerdrop=self.encoder_layerdrop,
        )
        self.decoder = FairseqStackConfig(
            **common, num_hidden_layers=self.decoder_layers, num_attention_heads=self.decoder_attention_heads,
            intermediate_size=self.decoder_ffn_dim, layerdrop=self.decoder_layerdrop, is_causal=True,
        )

    def to_dict(self):
        config = super().to_dict()
        config.pop("encoder", None)
        config.pop("decoder", None)
        return config
