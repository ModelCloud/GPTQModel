# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalized LASR encoder and CTC checkpoint configuration."""

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec


class LasrEncoderConfig(ModelingConfig):
    model_type = "lasr_encoder"
    attribute_map = {"activation_function": "hidden_act"}

    hidden_size: int = 512
    num_hidden_layers: int = 17
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    intermediate_size: int = 2048
    hidden_act: str = "silu"
    attention_bias: bool = False
    convolution_bias: bool = False
    conv_kernel_size: int = 32
    subsampling_conv_channels: int = 256
    num_mel_bins: int = 128
    subsampling_conv_kernel_size: int = 5
    subsampling_conv_stride: int = 2
    dropout: float = 0.1
    dropout_positions: float = 0.0
    layerdrop: float = 0.1
    activation_dropout: float = 0.1
    attention_dropout: float = 0.1
    max_position_embeddings: int = 10000
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-6
    feed_forward_residual_weights: tuple[float, float] = (1.5, 0.5)
    conv_residual_weights: tuple[float, float] = (2.0, 1.0)
    batch_norm_momentum: float = 0.01
    rope_parameters: dict | None = None
    is_causal: bool = False

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        if self.attention_heads <= 0 or self.hidden_size % self.attention_heads:
            raise ValueError("LASR attention heads must divide the hidden width")
        self.head_dim = self.head_dim or self.hidden_size // self.attention_heads
        self.key_value_heads = self.attention_heads
        if min(self.mel_bins, self.subsampling_conv_channels, self.subsampling_conv_kernel_size,
               self.subsampling_conv_stride, self.conv_kernel_size, self.head_dim) < 1 or self.head_dim % 2:
            raise ValueError("LASR requires positive convolution sizes and even rotary head width")
        if len(self.feed_forward_residual_weights) != 2 or len(self.conv_residual_weights) != 2:
            raise ValueError("LASR residual weights require a pair of coefficients")
        super().__post_init__(**kwargs)


class LasrCTCConfig(ModelingConfig):
    model_type = "lasr_ctc"
    sub_configs_defaults = {"encoder_config": SubConfigSpec(LasrEncoderConfig)}

    encoder_config: LasrEncoderConfig | dict | None = None
    vocab_size: int = 512
    pad_token_id: int = 0
    ctc_loss_reduction: str = "mean"
    ctc_zero_infinity: bool = True
    use_cache: bool = False
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.initializer_range = self.encoder_config.initializer_range

    @property
    def inputs_to_logits_ratio(self):
        return self.encoder_config.subsampling_conv_stride ** 2
