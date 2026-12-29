# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Kyutai STT configuration and its dense Mimi codec layout."""

from math import prod

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec


class MimiCodecConfig(ModelingConfig):
    model_type = "mimi"
    hidden_size: int = 512
    intermediate_size: int = 2048
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    head_dim: int = 64
    hidden_act: str = "gelu"
    max_position_embeddings: int = 8000
    sliding_window: int = 250
    attention_dropout: float = 0.0
    attention_bias: bool = False
    norm_eps: float = 1e-5
    layer_scale_initial_scale: float = 0.01
    audio_channels: int = 1
    sampling_rate: int = 24000
    num_filters: int = 64
    kernel_size: int = 7
    last_kernel_size: int = 3
    residual_kernel_size: int = 3
    num_residual_layers: int = 1
    compress: int = 2
    dilation_growth_rate: int = 2
    upsampling_ratios: list | tuple = (8, 6, 5, 4)
    upsample_groups: int = 512
    use_causal_conv: bool = True
    use_conv_shortcut: bool = False
    pad_mode: str = "constant"
    trim_right_ratio: float = 1.0
    codebook_size: int = 2048
    codebook_dim: int = 256
    num_quantizers: int = 32
    num_semantic_quantizers: int = 1
    vector_quantization_hidden_dimension: int = 256
    rope_parameters: dict | None = None
    use_cache: bool = False

    def __init__(self, **kwargs):
        kwargs.setdefault("rope_theta", 10000.0)
        super().__init__(**kwargs)
        if not self.use_causal_conv or self.pad_mode != "constant" or self.trim_right_ratio != 1.0:
            raise ValueError("Kyutai STT requires the causal Mimi codec with constant padding and right trim")
        if self.attention_bias or self.audio_channels != 1:
            raise ValueError("Kyutai STT requires the bias-free, mono Mimi codec")
        if self.vector_quantization_hidden_dimension != self.codebook_dim:
            raise ValueError("Mimi code vectors and quantizer projections must have the same width")
        if not 1 <= self.num_semantic_quantizers < self.num_quantizers:
            raise ValueError("Mimi needs both semantic and acoustic quantizers")

    @property
    def frame_size(self):
        return 2 * prod(self.upsampling_ratios)


class KyutaiSpeechToTextConfig(ModelingConfig):
    model_type = "kyutai_speech_to_text"
    sub_configs_defaults = {"codec_config": SubConfigSpec(MimiCodecConfig)}
    codec_config: MimiCodecConfig | dict | None = None

    vocab_size: int = 4001
    hidden_size: int = 2048
    ffn_dim: int = 11264
    num_hidden_layers: int = 48
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    head_dim: int = 64
    hidden_act: str = "silu"
    max_position_embeddings: int = 750
    sliding_window: int = 375
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-8
    attention_dropout: float = 0.0
    rope_parameters: dict | None = None
    bos_token_id: int = 48000
    pad_token_id: int = 3
    eos_token_id: int | None = None
    audio_bos_token_id: int = 2048
    audio_pad_token_id: int = 69569
    codebook_vocab_size: int = 2049
    num_codebooks: int = 32
    frame_size: int = 1920
    use_cache: bool = True
    tie_word_embeddings: bool = False

    def __init__(self, **kwargs):
        codec = kwargs.get("codec_config")
        if codec is None or isinstance(codec, dict):
            kwargs["codec_config"] = MimiCodecConfig.from_dict(dict(codec or {}))
        kwargs.setdefault("rope_theta", 100000.0)
        super().__init__(**kwargs)
        if self.frame_size != self.codec_config.frame_size:
            raise ValueError("Kyutai STT requires one decoder frame per Mimi codec frame")
        if self.num_codebooks > self.codec_config.num_quantizers:
            raise ValueError("Kyutai STT requests more codebooks than the Mimi checkpoint contains")
        if self.codec_config.codebook_size + 1 != self.codebook_vocab_size:
            raise ValueError("Kyutai STT requires one extra audio token per codebook for BOS")
        if self.tie_word_embeddings:
            raise ValueError("The Kyutai STT text head has a smaller vocabulary than its joint embedding")
