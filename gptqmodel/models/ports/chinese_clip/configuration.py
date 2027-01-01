# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert_decoders.configuration import BertConfig
from ..configuration import ModelingConfig
from ..native.clip.configuration_clip import CLIPVisionConfig


class ChineseCLIPTextConfig(BertConfig):
    model_type = "chinese_clip_text_model"
    vocab_size: int = 21128
    type_vocab_size: int = 2
    layer_norm_eps: float = 1e-12
    use_cache: bool = False
    is_decoder: bool = False
    add_pooling_layer: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.is_decoder or self.add_cross_attention:
            raise ValueError("Chinese CLIP requires bidirectional text encoding")


class ChineseCLIPVisionConfig(CLIPVisionConfig):
    model_type = "chinese_clip_vision_model"
    patch_size: int = 16


class ChineseCLIPConfig(ModelingConfig):
    model_type = "chinese_clip"
    text_config: dict | ChineseCLIPTextConfig | None = None
    vision_config: dict | ChineseCLIPVisionConfig | None = None
    projection_dim: int = 512
    logit_scale_init_value: float = 2.6592
    initializer_factor: float = 1.0
    sub_configs_defaults = {"text_config": ChineseCLIPTextConfig, "vision_config": ChineseCLIPVisionConfig}

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.text_config.is_decoder or self.text_config.add_cross_attention:
            raise ValueError("Chinese CLIP requires bidirectional text encoding")
