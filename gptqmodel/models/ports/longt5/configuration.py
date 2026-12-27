# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LongT5 configuration with local or transient-global encoder attention."""

from ..t5.configuration import T5Config, T5StackConfig


class LongT5EncoderConfig(T5StackConfig):
    model_type = "longt5_encoder"
    local_radius: int = 127
    global_block_size: int = 16
    encoder_attention_type: str = "local"


class LongT5Config(T5Config):
    model_type = "longt5"
    local_radius: int = 127
    global_block_size: int = 16
    encoder_attention_type: str = "local"
    scale_decoder_outputs: bool | None = None

    def __post_init__(self, **kwargs):
        if self.scale_decoder_outputs is None:
            self.scale_decoder_outputs = self.tie_word_embeddings
        super().__post_init__(**kwargs)

    def _build_encoder_config(self, fields):
        if self.encoder_attention_type not in {"local", "transient-global"}:
            raise ValueError(f"Unsupported LongT5 encoder attention type {self.encoder_attention_type!r}")
        if self.local_radius < 0 or self.global_block_size <= 0:
            raise ValueError("LongT5 requires a non-negative local radius and a positive global block size")
        return LongT5EncoderConfig(
            **fields, num_hidden_layers=self.layers_hidden, local_radius=self.local_radius,
            global_block_size=self.global_block_size, encoder_attention_type=self.encoder_attention_type,
        )
