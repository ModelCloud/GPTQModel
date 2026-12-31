# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..native.clip.configuration_clip import CLIPVisionConfig
from ..native.roberta.configuration_roberta import RobertaConfig


class AltCLIPTextConfig(RobertaConfig):
    model_type = "altclip_text_model"
    vocab_size: int = 250002
    max_position_embeddings: int = 514
    type_vocab_size: int = 1
    max_position_embeddings: int = 514
    project_dim: int = 768
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 24
    layer_norm_eps: float = 1e-5
    use_cache: bool = False
    is_decoder: bool = False


class AltCLIPVisionConfig(CLIPVisionConfig):
    model_type = "altclip_vision_model"
    patch_size: int = 14
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_attention_heads: int = 16
    num_hidden_layers: int = 24


class AltCLIPConfig(ModelingConfig):
    model_type = "altclip"
    text_config: dict | AltCLIPTextConfig | None = None
    vision_config: dict | AltCLIPVisionConfig | None = None
    projection_dim: int = 768
    logit_scale_init_value: float = 2.6592
    initializer_factor: float = 1.0
    sub_configs_defaults = {"text_config": AltCLIPTextConfig, "vision_config": AltCLIPVisionConfig}

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.text_config.is_decoder or self.text_config.add_cross_attention:
            raise ValueError("AltCLIP requires bidirectional text encoding")
