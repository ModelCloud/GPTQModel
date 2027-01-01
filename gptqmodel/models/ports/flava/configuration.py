# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..runtime.configuration import SubConfigSpec
from ..vit.configuration import ViTConfig


class FlavaTextConfig(ViTConfig):
    model_type = "flava_text_model"
    vocab_size: int = 30522
    type_vocab_size: int = 2
    max_position_embeddings: int = 512


class FlavaImageConfig(ViTConfig):
    model_type = "flava_image_model"
    mask_token: bool = True


class FlavaMultimodalConfig(ViTConfig):
    model_type = "flava_multimodal_model"
    num_hidden_layers: int = 6
    use_cls_token: bool = True


class FlavaConfig(ModelingConfig):
    model_type = "flava"
    image_config: dict | FlavaImageConfig | None = None
    text_config: dict | FlavaTextConfig | None = None
    multimodal_config: dict | FlavaMultimodalConfig | None = None
    has_multimodal_encoder: bool | None = None
    projection_dim: int = 768
    logit_scale_init_value: float = 2.6592
    sub_configs_defaults = {
        "image_config": FlavaImageConfig,
        "text_config": FlavaTextConfig,
        "multimodal_config": SubConfigSpec(FlavaMultimodalConfig, optional=True),
    }

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.has_multimodal_encoder is None:
            # Earlier paired-only exports copied the release config without the fusion weights.
            self.has_multimodal_encoder = self.multimodal_config is not None and not kwargs.get("quantization_config")
        if self.has_multimodal_encoder and self.multimodal_config is None:
            raise ValueError("FLAVA fusion requires multimodal_config")
