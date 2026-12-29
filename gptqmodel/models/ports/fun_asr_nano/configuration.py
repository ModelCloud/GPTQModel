# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the released Fun-ASR-Nano speech-to-text model."""

from ..configuration import ModelingConfig
from ..native.qwen3.configuration_qwen3 import Qwen3Config
from ..runtime import SubConfigSpec


class FunAsrNanoAdaptorConfig(ModelingConfig):
    model_type = "fun_asr_nano_adaptor"
    hidden_size: int = 1024
    intermediate_size: int = 256
    num_attention_heads: int = 8
    num_hidden_layers: int = 2
    layer_norm_eps: float = 1e-5
    hidden_act: str = "relu"
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0
    projector_hidden_size: int = 2048
    projector_hidden_act: str = "relu"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if min(self.hidden_size, self.intermediate_size, self.attention_heads, self.layers_hidden) < 1:
            raise ValueError("Fun-ASR-Nano requires positive layer dimensions")
        if self.hidden_size % self.attention_heads:
            raise ValueError("Fun-ASR-Nano attention heads must divide the hidden width")


class FunAsrNanoEncoderConfig(FunAsrNanoAdaptorConfig):
    model_type = "fun_asr_nano_encoder"
    hidden_size: int = 512
    intermediate_size: int = 2048
    num_attention_heads: int = 4
    num_hidden_layers: int = 70
    num_timestamp_prediction_layers: int = 20
    num_mel_bins: int = 80
    num_stacked_frames: int = 7
    fsmn_kernel_size: int = 11
    max_position_embeddings: int = 2049
    attention_dropout: float = 0.1
    hidden_dropout: float = 0.1

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if not 0 <= self.timestamp_prediction_layers < self.layers_hidden:
            raise ValueError("Fun-ASR-Nano requires at least one transcription layer")
        if min(self.mel_bins, self.stacked_frames, self.fsmn_kernel_size) < 1 or self.input_size % 2:
            raise ValueError("Fun-ASR-Nano requires positive feature dimensions and an even input width")

    @property
    def input_size(self):
        return self.mel_bins * self.stacked_frames


class FunAsrNanoConfig(ModelingConfig):
    model_type = "fun_asr_nano"
    sub_configs_defaults = {
        "audio_config": SubConfigSpec(FunAsrNanoEncoderConfig),
        "adaptor_config": SubConfigSpec(FunAsrNanoAdaptorConfig),
        "text_config": SubConfigSpec(Qwen3Config, init_kwargs={
            "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
            "num_attention_heads": 16, "num_key_value_heads": 8, "tie_word_embeddings": True,
        }),
    }
    _subconfig_type_aliases = {"adaptor_config": {"": FunAsrNanoAdaptorConfig.model_type}}
    audio_config: FunAsrNanoEncoderConfig | dict | None = None
    adaptor_config: FunAsrNanoAdaptorConfig | dict | None = None
    text_config: Qwen3Config | dict | None = None
    audio_token_id: int = 151646
    pad_token_id: int = 151643
    bos_token_id: int = 151643
    eos_token_id: int = 151645
    tie_word_embeddings: bool = True
    use_cache: bool = True
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.adaptor_config.hidden_size != self.text_config.hidden_size:
            raise ValueError("Fun-ASR-Nano adaptor output must match the text hidden width")
