# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the released LED encoder and decoder geometry."""

from ..configuration import ModelingConfig
from ..speech_to_text.configuration import FairseqStackConfig


class LEDStackConfig(FairseqStackConfig):
    model_type = "led_stack"
    attention_window: tuple[int, ...] = ()


class LEDConfig(ModelingConfig):
    model_type = "led"
    attribute_map = {
        "d_model": "hidden_size",
        "num_hidden_layers": "encoder_layers",
        "num_attention_heads": "encoder_attention_heads",
    }
    hidden_size: int = 1024
    vocab_size: int = 50265
    encoder_layers: int = 12
    decoder_layers: int = 12
    encoder_attention_heads: int = 16
    decoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096
    decoder_ffn_dim: int = 4096
    max_encoder_position_embeddings: int = 16384
    max_decoder_position_embeddings: int = 1024
    attention_window: int | tuple[int, ...] = 512
    encoder_layerdrop: float = 0.0
    decoder_layerdrop: float = 0.0
    activation_function: str = "gelu"
    activation_dropout: float = 0.0
    attention_dropout: float = 0.0
    dropout: float = 0.1
    init_std: float = 0.02
    is_encoder_decoder: bool = True
    use_cache: bool = True
    tie_word_embeddings: bool = True
    bos_token_id: int = 0
    pad_token_id: int = 1
    eos_token_id: int = 2
    decoder_start_token_id: int = 2

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if isinstance(self.attention_window, int):
            self.attention_window = (self.attention_window,) * self.encoder_layers
        else:
            self.attention_window = tuple(self.attention_window)
        if len(self.attention_window) != self.encoder_layers or any(
            window <= 0 or window % 2 for window in self.attention_window
        ):
            raise ValueError("LED requires a positive even attention window per encoder layer")
        if (
            min(self.encoder_layers, self.decoder_layers, self.encoder_attention_heads,
                self.decoder_attention_heads, self.hidden_size) <= 0
            or self.hidden_size % self.encoder_attention_heads
            or self.hidden_size % self.decoder_attention_heads
        ):
            raise ValueError("LED layer counts must be positive and attention heads must divide the hidden width")
        common = {
            "hidden_size": self.hidden_size, "vocab_size": self.vocab, "scale_embedding": False,
            "init_std": self.init_std, "dropout": self.dropout, "attention_dropout": self.attention_dropout,
            "activation_dropout": self.activation_dropout, "activation_function": self.activation_function,
            "pad_token_id": self.pad_token_id, "use_cache": self.use_cache,
        }
        self.encoder = LEDStackConfig(
            **common, num_hidden_layers=self.encoder_layers, num_attention_heads=self.encoder_attention_heads,
            intermediate_size=self.encoder_ffn_dim, max_position_embeddings=self.max_encoder_position_embeddings,
            layerdrop=self.encoder_layerdrop, attention_window=self.attention_window,
        )
        self.decoder = LEDStackConfig(
            **common, num_hidden_layers=self.decoder_layers, num_attention_heads=self.decoder_attention_heads,
            intermediate_size=self.decoder_ffn_dim, max_position_embeddings=self.max_decoder_position_embeddings,
            layerdrop=self.decoder_layerdrop, is_causal=True, is_encoder_decoder=True,
            attn_implementation=self._attn_implementation,
        )

    def to_dict(self):
        config = super().to_dict()
        config.pop("encoder", None)
        config.pop("decoder", None)
        return config
