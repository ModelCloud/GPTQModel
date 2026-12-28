# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint dimensions for Kosmos-2 CLIP and multimodal language decoding."""

from ..configuration import ModelingConfig
from ..native.clip.configuration_clip import CLIPVisionConfig
from ..runtime import ConfigBase


class Kosmos2TextConfig(ModelingConfig):
    model_type = "kosmos_2_text_model"
    base_config_key = "text_config"
    attribute_map = {
        "hidden_size": "embed_dim", "intermediate_size": "ffn_dim",
        "num_attention_heads": "attention_heads", "num_hidden_layers": "layers",
    }
    embed_dim: int = 2048
    ffn_dim: int = 8192
    attention_heads: int = 32
    layers: int = 24
    vocab_size: int = 65037
    max_position_embeddings: int = 2048
    dropout: float = 0.1
    attention_dropout: float = 0.1
    activation_dropout: float = 0.0
    activation_function: str = "gelu"
    init_std: float = 0.02
    layer_norm_eps: float = 1e-5
    layerdrop: float = 0.0
    scale_embedding: bool = True
    tie_word_embeddings: bool = True
    add_cross_attention: bool = False
    use_cache: bool = True
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2


class Kosmos2VisionConfig(CLIPVisionConfig):
    model_type = "kosmos_2_vision_model"
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    patch_size: int = 14


class Kosmos2Config(ModelingConfig):
    model_type = "kosmos-2"
    sub_configs = {"text_config": Kosmos2TextConfig, "vision_config": Kosmos2VisionConfig}
    text_config: dict | ConfigBase | None = None
    vision_config: dict | ConfigBase | None = None
    latent_query_num: int = 64
    tie_word_embeddings: bool = True
    is_encoder_decoder: bool = False

    def __post_init__(self, **kwargs):
        if self.text_config is None:
            self.text_config = Kosmos2TextConfig()
        elif isinstance(self.text_config, dict):
            self.text_config = Kosmos2TextConfig.from_dict(self.text_config)
        if self.vision_config is None:
            self.vision_config = Kosmos2VisionConfig()
        elif isinstance(self.vision_config, dict):
            self.vision_config = Kosmos2VisionConfig.from_dict(self.vision_config)
        if self.text_config.add_cross_attention:
            raise ValueError("Kosmos-2 conditions its decoder through image slots")
        if self.latent_query_num < 1:
            raise ValueError("Kosmos-2 requires at least one image latent query")
        super().__post_init__(**kwargs)
