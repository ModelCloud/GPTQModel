# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize released SpeechT5 stack and acoustic frontend dimensions."""

from ..configuration import ModelingConfig
from ..speech_to_text.configuration import FairseqStackConfig
from ..wav2vec2.configuration import Wav2Vec2Config


class SpeechT5EncoderConfig(Wav2Vec2Config):
    model_type = "speecht5_encoder"
    relative_position_limit: int = 160

    @property
    def feature_norm_eps(self):
        return 1e-5


class SpeechT5DecoderConfig(FairseqStackConfig):
    model_type = "speecht5_decoder"
    layer_norm_eps: float = 1e-5
    positional_dropout: float = 0.1


class SpeechT5Config(ModelingConfig):
    model_type = "speecht5"
    attribute_map = {
        "num_hidden_layers": "decoder_layers",
        "num_attention_heads": "decoder_attention_heads",
        "activation_function": "hidden_act",
        "dropout": "hidden_dropout",
        "init_std": "initializer_range",
    }
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    use_cache: bool = True
    hidden_size: int = 768
    vocab_size: int = 81
    encoder_layers: int = 12
    decoder_layers: int = 6
    encoder_attention_heads: int = 12
    decoder_attention_heads: int = 12
    encoder_ffn_dim: int = 3072
    decoder_ffn_dim: int = 3072
    encoder_layerdrop: float = 0.1
    decoder_layerdrop: float = 0.1
    hidden_act: str = "gelu"
    attention_dropout: float = 0.1
    activation_dropout: float = 0.1
    hidden_dropout: float = 0.1
    positional_dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    scale_embedding: bool = False
    encoder_max_relative_position: int = 160
    conv_dim: list[int] | tuple[int, ...] = (512,) * 7
    conv_kernel: list[int] | tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2)
    conv_stride: list[int] | tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)
    conv_bias: bool = False
    feat_extract_norm: str = "group"
    feat_extract_activation: str = "gelu"
    feat_proj_dropout: float = 0.0
    num_conv_pos_embeddings: int = 128
    num_conv_pos_embedding_groups: int = 16
    apply_spec_augment: bool = True
    mask_time_prob: float = 0.05
    mask_feature_prob: float = 0.0
    bos_token_id: int = 0
    pad_token_id: int = 1
    eos_token_id: int = 2
    decoder_start_token_id: int = 2

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and "SpeechT5ForSpeechToText" not in self.architectures:
            raise ValueError("SpeechT5 requires a SpeechT5ForSpeechToText checkpoint")
        if self.encoder_max_relative_position < 1:
            raise ValueError("SpeechT5 requires a positive relative position limit")
        shared = {
            "hidden_size": self.hidden_size, "activation_function": self.activation_function,
            "dropout": self.dropout, "attention_dropout": self.attention_dropout,
            "activation_dropout": self.activation_dropout, "layer_norm_eps": self.layer_norm_eps,
            "init_std": self.init_std, "pad_token_id": self.pad_token_id,
        }
        self.encoder = SpeechT5EncoderConfig(
            **shared, num_hidden_layers=self.encoder_layers, num_attention_heads=self.encoder_attention_heads,
            intermediate_size=self.encoder_ffn_dim, layerdrop=self.encoder_layerdrop,
            conv_dim=self.conv_dim, conv_kernel=self.conv_kernel, conv_stride=self.conv_stride, conv_bias=self.conv_bias,
            feat_extract_norm=self.feat_extract_norm, feat_extract_activation=self.feat_extract_activation,
            feat_proj_dropout=self.feat_proj_dropout, num_conv_pos_embeddings=self.num_conv_pos_embeddings,
            num_conv_pos_embedding_groups=self.num_conv_pos_embedding_groups,
            relative_position_limit=self.encoder_max_relative_position, apply_spec_augment=self.apply_spec_augment,
            mask_time_prob=self.mask_time_prob, mask_feature_prob=self.mask_feature_prob,
        )
        self.decoder = SpeechT5DecoderConfig(
            **shared, num_hidden_layers=self.layers_hidden, num_attention_heads=self.attention_heads,
            intermediate_size=self.decoder_ffn_dim, layerdrop=self.decoder_layerdrop,
            positional_dropout=self.positional_dropout, scale_embedding=self.scale_embedding,
            vocab_size=self.vocab, is_causal=True, use_cache=self.use_cache,
        )

    def to_dict(self):
        result = super().to_dict()
        result.pop("encoder", None)
        result.pop("decoder", None)
        return result
