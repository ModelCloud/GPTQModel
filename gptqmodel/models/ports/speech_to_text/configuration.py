# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the encoder and decoder dimensions of Fairseq Speech2Text."""

from ..configuration import ModelingConfig


class FairseqStackConfig(ModelingConfig):
    model_type = "fairseq_stack"
    hidden_size: int = 256
    intermediate_size: int = 2048
    num_hidden_layers: int = 6
    num_attention_heads: int = 4
    activation_function: str = "relu"
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    dropout: float = 0.1
    layerdrop: float = 0.0
    scale_embedding: bool = True
    init_std: float = 0.02
    layer_norm_eps: float = 1e-5
    is_causal: bool = False
    vocab_size: int = 10000
    use_cache: bool = True
    max_position_embeddings: int = 1024
    pad_token_id: int = 1


class Speech2TextStackConfig(FairseqStackConfig):
    model_type = "speech_to_text_stack"
    input_features: int = 80
    conv_channels: int = 1024
    conv_kernel_sizes: tuple[int, ...] = (5, 5)


class Speech2TextConfig(ModelingConfig):
    model_type = "speech_to_text"
    attribute_map = {"hidden_size": "d_model", "num_hidden_layers": "encoder_layers",
                     "num_attention_heads": "encoder_attention_heads"}
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    use_cache: bool = True
    d_model: int = 256
    vocab_size: int = 10000
    encoder_layers: int = 12
    decoder_layers: int = 6
    encoder_attention_heads: int = 4
    decoder_attention_heads: int = 4
    encoder_ffn_dim: int = 2048
    decoder_ffn_dim: int = 2048
    encoder_layerdrop: float = 0.0
    decoder_layerdrop: float = 0.0
    activation_function: str = "relu"
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    dropout: float = 0.1
    init_std: float = 0.02
    scale_embedding: bool = True
    max_source_positions: int = 6000
    max_target_positions: int = 1024
    num_conv_layers: int = 2
    conv_channels: int = 1024
    conv_kernel_sizes: tuple[int, ...] = (5, 5)
    input_feat_per_channel: int = 80
    input_channels: int = 1
    bos_token_id: int = 0
    pad_token_id: int = 1
    eos_token_id: int = 2
    decoder_start_token_id: int = 2

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if not self.conv_kernel_sizes or len(self.conv_kernel_sizes) != self.conv_layers or not all(k > 0 for k in self.conv_kernel_sizes):
            raise ValueError("Supply one positive convolution kernel size per Speech2Text subsampling layer")
        if self.hidden_size < 4 or self.conv_channels <= 0 or self.conv_channels % 2:
            raise ValueError("Invalid channel geometry for Speech2Text subsampling and positions")
        common = {
            "hidden_size": self.hidden_size, "vocab_size": self.vocab, "activation_function": self.activation_function,
            "dropout": self.dropout, "attention_dropout": self.attention_dropout, "activation_dropout": self.activation_dropout,
            "init_std": self.init_std, "scale_embedding": self.scale_embedding, "pad_token_id": self.pad_token_id,
            "use_cache": self.use_cache,
        }
        self.encoder = Speech2TextStackConfig(
            **common, intermediate_size=self.encoder_ffn_dim, num_hidden_layers=self.layers_hidden,
            num_attention_heads=self.attention_heads, layerdrop=self.encoder_layerdrop,
            max_position_embeddings=self.max_source_positions, input_features=self.input_feat_per_channel * self.input_channels,
            conv_channels=self.conv_channels, conv_kernel_sizes=tuple(self.conv_kernel_sizes),
        )
        self.decoder = Speech2TextStackConfig(
            **common, intermediate_size=self.decoder_ffn_dim, num_hidden_layers=self.decoder_layers,
            num_attention_heads=self.decoder_attention_heads, layerdrop=self.decoder_layerdrop,
            max_position_embeddings=self.max_target_positions, is_causal=True,
        )

    def to_dict(self):
        result = super().to_dict()
        result.pop("encoder", None)
        result.pop("decoder", None)
        return result
