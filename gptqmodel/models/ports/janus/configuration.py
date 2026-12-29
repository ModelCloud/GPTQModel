# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from huggingface_hub.dataclasses import strict

from ..configuration import ModelingConfig
from ..native.auto import NativeConfig
from ..native.siglip.configuration_siglip import SiglipVisionConfig
from ..runtime import ConfigBase, SubConfigSpec


@strict
class JanusVisionConfig(SiglipVisionConfig):
    model_type = "janus_vision_model"
    hidden_size: int = 1024
    image_size: int = 384
    patch_size: int = 16
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    hidden_act: str = "gelu"
    vision_use_head: bool = False
    mlp_ratio: float = 4.0
    projection_dim: int = 2048
    depth: int = 2
    num_image_tokens: int | None = None
    attention_bias: bool = True
    use_qk_norm: bool = False
    hidden_dropout_rate: float = 0.0
    projection_dropout: float = 0.0

    def __post_init__(self, **kwargs):
        self.intermediate_size = int(self.hidden_size * self.mlp_ratio)
        slots = (self.image_size // self.patch_size) ** 2
        if self.num_image_tokens is None:
            self.num_image_tokens = slots
        if self.num_image_tokens != slots:
            raise ValueError("Janus image token count must match its square patch grid")
        if self.vision_use_head or self.use_qk_norm:
            raise ValueError("Janus requires its headless vision tower without query/key normalization")
        if self.depth < 1:
            raise ValueError("Janus image alignment requires at least one projection")
        super().__post_init__(**kwargs)


@strict
class JanusConfig(ModelingConfig):
    model_type = "janus"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(
            config_class=NativeConfig,
            model_type="llama",
            init_kwargs={
                "hidden_size": 2048, "intermediate_size": 5632, "num_hidden_layers": 24,
                "num_attention_heads": 16, "num_key_value_heads": 16, "vocab_size": 102400,
            },
        ),
        "vision_config": SubConfigSpec(config_class=JanusVisionConfig, model_type="janus_vision_model"),
    }

    text_config: dict | ConfigBase | None = None
    vision_config: dict | ConfigBase | None = None
    vq_config: dict | ConfigBase | None = None
    tie_word_embeddings: bool = False
    image_token_id: int = 100581

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.vision_config.projection_dim != self.text_config.hidden_size:
            raise ValueError("Janus image projection width must match the text decoder width")
        if not 0 <= self.image_token_id < self.text_config.vocab:
            raise ValueError("Janus image token ID must be within the text vocabulary")
