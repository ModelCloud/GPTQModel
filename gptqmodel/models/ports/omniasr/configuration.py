# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from transformers.configuration_utils import PreTrainedConfig

from ..native.llama.configuration_llama import LlamaConfig


class OmniASRAudioConfig(PreTrainedConfig):
    model_type = "omniasr_audio"
    base_config_key = "audio_config"

    hidden_size: int = 1024
    conv_dim: list[int] | tuple[int, ...] = (512,) * 7
    conv_kernel: list[int] | tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2)
    conv_stride: list[int] | tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)
    conv_bias: bool = True
    num_attention_heads: int = 16
    num_hidden_layers: int = 24
    num_conv_pos_embeddings: int = 128
    num_conv_pos_embedding_groups: int = 16
    intermediate_size: int = 4096
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.1
    layerdrop: float = 0.1
    activation_dropout: float = 0.1
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-5
    hidden_act: str = "gelu"


class OmniASRCTCConfig(PreTrainedConfig):
    model_type = "omniasr_ctc"
    sub_configs_defaults = {"audio_config": OmniASRAudioConfig}
    audio_config: dict | OmniASRAudioConfig | None = None
    vocab_size: int = 10288
    blank_token_id: int = 0
    pad_token_id: int = 1
    ctc_loss_reduction: str = "mean"
    ctc_zero_infinity: bool = False
    initializer_range: float = 0.02


class OmniASRConfig(PreTrainedConfig):
    model_type = "omniasr"
    sub_configs_defaults = {"audio_config": OmniASRAudioConfig, "text_config": LlamaConfig}
    audio_config: dict | OmniASRAudioConfig | None = None
    text_config: dict | LlamaConfig | None = None
    audio_token_id: int = 10289
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        if self.text_config is None:
            self.text_config = LlamaConfig(
                vocab_size=11984, intermediate_size=2816, num_hidden_layers=12,
                num_attention_heads=8, max_position_embeddings=8192, rms_norm_eps=1e-5,
            )
        super().__post_init__(**kwargs)
