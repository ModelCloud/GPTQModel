# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..native.bart.configuration_bart import BartConfig


class StandaloneDecoderConfig(BartConfig):
    decoder_vocab_size: int | None = None

    @property
    def output_vocab_size(self):
        return self.decoder_vocab_size or self.vocab_size

    attribute_map = {"hidden_size": "d_model", "num_hidden_layers": "decoder_layers",
                     "num_attention_heads": "decoder_attention_heads"}
    cross_attention_hidden_size: int | None = None
    use_bias: bool = True


class BigBirdPegasusConfig(StandaloneDecoderConfig):
    model_type = "bigbird_pegasus"
    use_bias: bool = False
    vocab_size: int = 96103
    max_position_embeddings: int = 4096
    decoder_layers: int = 16
    activation_function: str = 'gelu_new'
    scale_embedding: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 1
    encoder_layers: int = 16


class BlenderbotConfig(StandaloneDecoderConfig):
    model_type = "blenderbot"
    d_model: int = 2560
    vocab_size: int = 8008
    max_position_embeddings: int = 128
    decoder_layers: int = 24
    decoder_attention_heads: int = 32
    encoder_attention_heads: int = 32
    decoder_ffn_dim: int = 10240
    pad_token_id: int = 0
    bos_token_id: int = 1
    decoder_start_token_id: int = 1
    encoder_layers: int = 2
    encoder_ffn_dim: int = 10240


class BlenderbotSmallConfig(StandaloneDecoderConfig):
    model_type = "blenderbot-small"
    d_model: int = 512
    max_position_embeddings: int = 512
    decoder_layers: int = 8
    decoder_ffn_dim: int = 2048
    pad_token_id: int = 0
    bos_token_id: int = 1
    decoder_start_token_id: int = 1
    encoder_layers: int = 8
    encoder_ffn_dim: int = 2048


class MarianConfig(StandaloneDecoderConfig):
    model_type = "marian"
    share_encoder_decoder_embeddings: bool = True
    vocab_size: int = 58101
    pad_token_id: int = 58100
    bos_token_id: int | None = None
    eos_token_id: int = 0
    decoder_start_token_id: int = 58100
    forced_eos_token_id: int = 0

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.decoder_vocab_size is None:
            self.decoder_vocab_size = self.vocab


class MBartConfig(StandaloneDecoderConfig):
    model_type = "mbart"
    decoder_start_token_id: int | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.decoder_vocab_size is None:
            self.decoder_vocab_size = self.vocab


class MvpConfig(StandaloneDecoderConfig):
    model_type = "mvp"
    vocab_size: int = 50267


class PegasusConfig(StandaloneDecoderConfig):
    model_type = "pegasus"
    pad_token_id: int = 0
    eos_token_id: int = 1
    decoder_start_token_id: int = 0
    forced_eos_token_id: int = 1


class PLBartConfig(StandaloneDecoderConfig):
    model_type = "plbart"
    d_model: int = 768
    vocab_size: int = 50005
    decoder_layers: int = 6
    decoder_attention_heads: int = 12
    encoder_attention_heads: int = 12
    decoder_ffn_dim: int = 3072
    attention_dropout: float = 0.1
    scale_embedding: bool = True
    encoder_layers: int = 6
    encoder_ffn_dim: int = 3072


class TrOCRConfig(StandaloneDecoderConfig):
    model_type = "trocr"
    max_position_embeddings: int = 512
    use_learned_position_embeddings: bool = True
    layernorm_embedding: bool = True
