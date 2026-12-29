# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Geometry for a shared frame encoder and Qwen2 text decoder."""

from ..configuration import ModelingConfig
from ..native.qwen2.configuration_qwen2 import Qwen2Config
from ..runtime import ConfigBase, SubConfigSpec


class VideoLlama3VisionConfig(ModelingConfig):
    model_type = "video_llama_3_vision"
    base_config_key = "vision_config"
    default_rope_type = "axial"

    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_channels: int = 3
    patch_size: int = 16
    hidden_act: str = "gelu_pytorch_tanh"
    layer_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    rope_parameters: dict | None = None
    max_position_embeddings: int = 0

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.attention_heads <= 0 or self.hidden_size % (4 * self.attention_heads):
            raise ValueError("VideoLLaMA3 vision head width must be divisible by four")
        if self.rope_parameters["rope_type"] != "axial":
            raise ValueError("VideoLLaMA3 vision uses axial rotary positions")


class VideoLlama3Config(ModelingConfig):
    model_type = "video_llama_3"
    sub_configs_defaults = {
        "vision_config": VideoLlama3VisionConfig,
        "text_config": SubConfigSpec(config_class=Qwen2Config, model_type="qwen2"),
    }

    vision_config: dict | ConfigBase | None = None
    text_config: dict | ConfigBase | None = None
    image_token_id: int = 151655
    video_token_id: int = 151656
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.tie_word_embeddings = self.tie_word_embeddings or self.text_config.tie_word_embeddings
