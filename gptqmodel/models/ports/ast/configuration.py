# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..configuration import ModelingConfig


class ASTConfig(ModelingConfig):
    model_type = "audio-spectrogram-transformer"
    attribute_map = {"attention_probs_dropout_prob": "attention_dropout"}
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.0
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    max_length: int = 1024
    num_mel_bins: int = 128
    patch_size: int = 16
    frequency_stride: int = 10
    time_stride: int = 10
    qkv_bias: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if min(self.frequency_stride, self.time_stride, self.patch_size) < 1:
            raise ValueError("AST requires positive patch and stride dimensions")
        if self.patch_size > min(self.max_length, self.num_mel_bins):
            raise ValueError("AST patches must fit the spectrogram")
        if self.hidden_dropout_prob:
            raise ValueError("AST inference supports checkpoints with zero hidden dropout")
