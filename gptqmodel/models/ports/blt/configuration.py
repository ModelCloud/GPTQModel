# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from transformers import PreTrainedConfig

from ..configuration import ModelingConfig
from ..native.llama.configuration_llama import LlamaConfig


class _ByteTransformerConfig(LlamaConfig):
    default_theta = 500000.0
    vocab_size: int = 260
    rms_norm_eps: float = 1e-5
    dropout: float = 0.0
    bos_token_id: int | None = None
    eos_token_id: int | None = None

    def __post_init__(self, **kwargs):
        self.rms_norm_eps = kwargs.pop("norm_eps", self.rms_norm_eps)
        self.attention_dropout = self.dropout
        super().__post_init__(**kwargs)


class BltPatcherConfig(_ByteTransformerConfig):
    model_type = "blt_patcher"
    default_theta = 10000.0
    hidden_size: int = 768
    num_hidden_layers: int = 14
    num_attention_heads: int = 12
    max_position_embeddings: int = 8192
    intermediate_size: int = 2048
    sliding_window: int = 512


class BltLocalEncoderConfig(_ByteTransformerConfig):
    model_type = "blt_local_encoder"
    hidden_size: int = 1024
    hidden_size_global: int = 2048
    num_attention_heads: int = 16
    num_hidden_layers: int = 1
    intermediate_size: int = 2730
    max_position_embeddings: int = 24576
    cross_attn_all_layers: bool = False
    cross_attn_k: int = 2
    sliding_window: int = 512


class BltLocalDecoderConfig(BltLocalEncoderConfig):
    model_type = "blt_local_decoder"
    num_hidden_layers: int = 9
    intermediate_size: int = 2816
    cross_attn_all_layers: bool = True


class BltGlobalTransformerConfig(_ByteTransformerConfig):
    model_type = "blt_global_transformer"
    hidden_size: int = 2048
    num_hidden_layers: int = 25
    num_attention_heads: int = 16
    intermediate_size: int = 5632
    max_position_embeddings: int = 4096
    encoder_cross_output_size: int | None = None


class BltConfig(ModelingConfig):
    model_type = "blt"
    sub_configs_defaults = {
        "encoder_config": BltLocalEncoderConfig,
        "decoder_config": BltLocalDecoderConfig,
        "patcher_config": BltPatcherConfig,
        "global_config": BltGlobalTransformerConfig,
    }
    vocab_size: int = 260
    max_position_embeddings: int = 4096
    patch_in_forward: bool = True
    patch_size: int = 4
    patching_mode: str = "entropy"
    patching_threshold: float | None = 1.335442066192627
    patching_batch_size: int = 1
    max_patch_length: int | None = None
    local_attention_window_len: int | None = 512
    cross_attn_k: int = 2
    encoder_hash_byte_group_size: list | None = None
    encoder_hash_byte_group_vocab: int = 500002
    encoder_hash_byte_group_nb_functions: int = 1
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False
    use_cache: bool = True
    bos_token_id: int | None = None
    eos_token_id: int | None = None
    pad_token_id: int | None = None
    encoder_config: dict | PreTrainedConfig | None = None
    decoder_config: dict | PreTrainedConfig | None = None
    patcher_config: dict | PreTrainedConfig | None = None
    global_config: dict | PreTrainedConfig | None = None

    def __post_init__(self, **kwargs):
        if self.encoder_hash_byte_group_size is None:
            self.encoder_hash_byte_group_size = list(range(3, 9))
        super().__post_init__(**kwargs)
