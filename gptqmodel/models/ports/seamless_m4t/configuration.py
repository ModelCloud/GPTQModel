# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint geometry for the speech to text path of SeamlessM4T v1."""

from typing import ClassVar

from ..configuration import ModelingConfig
from ..m2m100.configuration import M2M100StackConfig


class SeamlessM4TEncoderConfig(ModelingConfig):
    model_type = "seamless_m4t_speech_encoder"
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 12
    dropout: float = 0.0
    attention_dropout: float = 0.1
    activation_dropout: float = 0.0
    conformer_conv_dropout: float = 0.0
    layer_norm_eps: float = 1e-5
    layerdrop: float = 0.1
    activation_function: str = "swish"
    position_mode: str = "relative"
    conformer_kernel: int = 31
    input_features: int = 160
    adapter_layers: int = 1
    adapter_kernel: int = 8
    adapter_stride: int = 8
    adapter_dropout: float = 0.1
    adapter_activation: str = "relu"
    is_causal: bool = False


class SeamlessM4TConfig(ModelingConfig):
    model_type = "seamless_m4t"
    encoder_config_class: ClassVar[type[SeamlessM4TEncoderConfig]] = SeamlessM4TEncoderConfig
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    use_cache: bool = True
    hidden_size: int = 1024
    vocab_size: int = 256206
    decoder_layers: int = 12
    decoder_attention_heads: int = 16
    decoder_ffn_dim: int = 4096
    decoder_layerdrop: float = 0.05
    max_position_embeddings: int = 4096
    dropout: float = 0.1
    attention_dropout: float = 0.1
    activation_dropout: float = 0.0
    activation_function: str = "relu"
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-5
    scale_embedding: bool = True
    feature_projection_input_dim: int = 160
    speech_encoder_layers: int = 12
    speech_encoder_attention_heads: int = 16
    speech_encoder_intermediate_size: int = 4096
    speech_encoder_dropout: float = 0.0
    speech_encoder_layerdrop: float = 0.1
    speech_encoder_hidden_act: str = "swish"
    conv_depthwise_kernel_size: int = 31
    position_embeddings_type: str = "relative"
    add_adapter: bool = True
    num_adapter_layers: int = 1
    adaptor_kernel_size: int = 8
    adaptor_stride: int = 8
    adaptor_dropout: float = 0.1
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3
    decoder_start_token_id: int = 3

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        position_mode = self.encoder_config_class.position_mode
        if self.position_embeddings_type != position_mode:
            raise ValueError(f"{self.model_type} speech-to-text requires {position_mode} speech positions")
        if self.hidden_size < 4 or self.hidden_size % 2 or self.conv_depthwise_kernel_size % 2 != 1:
            raise ValueError("Invalid SeamlessM4T Conformer width or depthwise kernel")
        self.encoder = self.encoder_config_class(**self._encoder_options())
        self.decoder = M2M100StackConfig(
            hidden_size=self.hidden_size, vocab_size=self.vocab, intermediate_size=self.decoder_ffn_dim,
            num_hidden_layers=self.decoder_layers, num_attention_heads=self.decoder_attention_heads,
            activation_function=self.activation_function, dropout=self.dropout, attention_dropout=self.attention_dropout,
            activation_dropout=self.activation_dropout, layerdrop=self.decoder_layerdrop, init_std=self.initializer_range,
            scale_embedding=self.scale_embedding, pad_token_id=self.pad_token_id, use_cache=self.use_cache,
            max_position_embeddings=self.max_position_embeddings, is_causal=True, layer_norm_eps=self.layer_norm_eps,
        )

    def _encoder_options(self):
        return {
            "hidden_size": self.hidden_size, "intermediate_size": self.speech_encoder_intermediate_size,
            "num_attention_heads": self.speech_encoder_attention_heads, "num_hidden_layers": self.speech_encoder_layers,
            "dropout": self.speech_encoder_dropout, "attention_dropout": self.speech_encoder_dropout,
            "activation_dropout": self.speech_encoder_dropout, "conformer_conv_dropout": self.speech_encoder_dropout,
            "layer_norm_eps": self.layer_norm_eps, "layerdrop": self.speech_encoder_layerdrop,
            "activation_function": self.speech_encoder_hidden_act, "position_mode": self.position_embeddings_type,
            "conformer_kernel": self.conv_depthwise_kernel_size, "input_features": self.feature_projection_input_dim,
            "adapter_layers": self.num_adapter_layers if self.add_adapter else 0,
            "adapter_kernel": self.adaptor_kernel_size, "adapter_stride": self.adaptor_stride,
            "adapter_dropout": self.adaptor_dropout, "adapter_activation": self.activation_function,
        }

    def to_dict(self):
        result = super().to_dict()
        result.pop("encoder", None)
        result.pop("decoder", None)
        return result
