# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..vit.configuration import ViTConfig


class FlavaTextConfig(ViTConfig):
    model_type = "flava_text_model"
    vocab_size: int = 30522
    type_vocab_size: int = 2
    max_position_embeddings: int = 512


class FlavaImageConfig(ViTConfig):
    model_type = "flava_image_model"


class FlavaConfig(ModelingConfig):
    model_type = "flava"
    image_config: dict | FlavaImageConfig | None = None
    text_config: dict | FlavaTextConfig | None = None
    projection_dim: int = 768
    logit_scale_init_value: float = 2.6592
    sub_configs_defaults = {"image_config": FlavaImageConfig, "text_config": FlavaTextConfig}
