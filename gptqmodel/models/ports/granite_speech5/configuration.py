# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration boundary for Granite Speech 5.0 TurboCTC."""

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec


class GraniteSpeech5EncoderConfig(ModelingConfig):
    model_type = "granite_speech5_encoder"
    attribute_map = {
        "activation_function": "hidden_act",
        "attention_window": "context_size",
        "relative_position_limit": "max_position_embeddings",
        "subsampling_layers": "subsample_layers",
    }

    vocab_size: int = 16384
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 16
    num_attention_heads: int = 8
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    num_mel_bins: int = 80
    hidden_act: str = "silu"
    max_position_embeddings: int = 512
    context_size: int = 128
    conv_kernel_size: int = 7
    conv_expansion_factor: int = 2
    subsample_layers: list[int] | tuple[int, ...] | None = None
    attention_bias: bool = True
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    initializer_range: float = 0.02
    is_causal: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.attention_heads < 1 or self.hidden_size < 1:
            raise ValueError("Granite Speech 5 requires a positive attention and hidden width")
        if self.head_dim is None:
            if self.hidden_size % self.attention_heads:
                raise ValueError("Granite Speech 5 requires attention heads to divide the hidden width")
            self.head_dim = self.hidden_size // self.attention_heads
        if self.key_value_heads is None:
            self.key_value_heads = self.attention_heads
        if self.key_value_heads != self.attention_heads:
            raise ValueError("Granite Speech 5 released projections require matching query and key-value heads")
        if self.subsampling_layers is None:
            self.subsampling_layers = (0, 1)
        else:
            self.subsampling_layers = tuple(self.subsampling_layers)
        if (
            self.layers_hidden < 2
            or len(set(self.subsampling_layers)) != len(self.subsampling_layers)
            or any(index not in range(self.layers_hidden) for index in self.subsampling_layers)
        ):
            raise ValueError("Granite Speech 5 requires at least two blocks and distinct in-range subsampling indices")
        if not 0 < self.attention_window <= self.relative_position_limit:
            raise ValueError("Granite Speech 5 attention windows must fit the relative key table")
        if min(self.head_dim, self.mel_bins, self.conv_expansion_factor, self.conv_kernel_size) < 1 or not self.conv_kernel_size % 2:
            raise ValueError("Granite Speech 5 requires positive acoustic dimensions and an odd convolution kernel")

    @property
    def conditioning_layer(self):
        return self.layers_hidden // 2

    @property
    def subsampling_factor(self):
        return 2 ** len(self.subsampling_layers)


class GraniteSpeech5CTCConfig(ModelingConfig):
    model_type = "granite_speech5_ctc"
    sub_configs_defaults = {"encoder_config": SubConfigSpec(GraniteSpeech5EncoderConfig)}

    encoder_config: GraniteSpeech5EncoderConfig | dict | None = None
    vocab_size: int = 16384
    pad_token_id: int = 0
    ctc_loss_reduction: str = "mean"
    ctc_zero_infinity: bool = True
    use_cache: bool = False
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.vocab != self.encoder_config.vocab:
            raise ValueError("Granite Speech 5 encoder vocabulary must match the CTC vocabulary")
        self.initializer_range = self.encoder_config.initializer_range

    @property
    def inputs_to_logits_ratio(self):
        return self.encoder_config.subsampling_factor
