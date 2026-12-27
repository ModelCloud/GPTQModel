# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configuration for Wav2Vec2-Conformer CTC."""

from ..wav2vec2.configuration import Wav2Vec2Config


class Wav2Vec2ConformerConfig(Wav2Vec2Config):
    model_type = "wav2vec2-conformer"
    attribute_map = {
        **Wav2Vec2Config.attribute_map,
        "position_mode": "position_embeddings_type",
        "conformer_kernel": "conv_depthwise_kernel_size",
        "max_position_embeddings": "max_source_positions",
    }

    position_embeddings_type: str = "relative"
    conv_depthwise_kernel_size: int = 31
    conformer_conv_dropout: float = 0.1
    max_source_positions: int = 5000
    rotary_embedding_base: float = 10000.0
    hidden_act: str = "swish"
    rope_parameters: dict | None = None

    @property
    def head_dim(self):
        return self.hidden_size // self.attention_heads

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": self.rotary_embedding_base}
        super().__post_init__(**kwargs)
        if self.position_mode not in {"relative", "rotary"}:
            raise ValueError("Wav2Vec2-Conformer CTC requires relative or rotary positions")
        if self.hidden_size <= 0 or self.attention_heads <= 0 or self.hidden_size % self.attention_heads:
            raise ValueError("Wav2Vec2-Conformer attention heads must divide the hidden size")
        if self.hidden_size % 2 or (self.position_mode == "rotary" and self.head_dim % 2):
            raise ValueError("Wav2Vec2-Conformer position encoding requires paired channels")
        if self.conformer_kernel <= 0 or self.conformer_kernel % 2 == 0:
            raise ValueError("Wav2Vec2-Conformer requires a positive odd depthwise convolution kernel")
