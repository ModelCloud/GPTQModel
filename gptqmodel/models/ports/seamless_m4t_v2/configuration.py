# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SeamlessM4T v2 speech and text translation geometry."""

from typing import ClassVar

from ..runtime.generation_config import GenerationConfig
from ..seamless_m4t.configuration import SeamlessM4TConfig, SeamlessM4TEncoderConfig
from ..seamless_m4t.text import SeamlessM4TTextConfig


class SeamlessM4Tv2EncoderConfig(SeamlessM4TEncoderConfig):
    model_type = "seamless_m4t_v2_speech_encoder"
    position_mode: str = "relative_key"
    relative_left: int = 64
    relative_right: int = 8
    chunk_size: int | None = 20000
    left_chunks: int = 128

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if min(self.relative_left, self.relative_right) < 0:
            raise ValueError("SeamlessM4T v2 relative position limits must be nonnegative")
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError("SeamlessM4T v2 speech chunk size must be positive")


class SeamlessM4Tv2Config(SeamlessM4TConfig):
    model_type = "seamless_m4t_v2"
    encoder_config_class: ClassVar[type[SeamlessM4TEncoderConfig]] = SeamlessM4Tv2EncoderConfig
    vocab_size: int = 256102
    decoder_layers: int = 24
    decoder_ffn_dim: int = 8192
    speech_encoder_layers: int = 24
    position_embeddings_type: str = "relative_key"
    left_max_position_embeddings: int = 64
    right_max_position_embeddings: int = 8
    speech_encoder_chunk_size: int | None = 20000
    speech_encoder_left_chunk_num: int = 128

    def _encoder_options(self):
        return dict(
            super()._encoder_options(),
            relative_left=self.left_max_position_embeddings,
            relative_right=self.right_max_position_embeddings,
            chunk_size=self.speech_encoder_chunk_size,
            left_chunks=self.speech_encoder_left_chunk_num,
        )


class SeamlessM4Tv2GenerationConfig(GenerationConfig):
    def __init__(self, **kwargs):
        # The original sidecar embeds unit synthesis tables, including a full ID-to-piece map.
        for key in ("char_to_id", "id_to_text", "t2u_lang_code_to_id", "vocoder_lang_code_to_id"):
            kwargs.pop(key, None)
        super().__init__(**kwargs)


class SeamlessM4Tv2TextConfig(SeamlessM4TTextConfig):
    model_type = "seamless_m4t_v2"
    vocab_size: int = 256102
    encoder_layers: int = 24
    decoder_layers: int = 24
    encoder_ffn_dim: int = 8192
    decoder_ffn_dim: int = 8192
