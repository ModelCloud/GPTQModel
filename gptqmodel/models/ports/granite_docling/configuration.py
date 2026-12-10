# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from transformers import PreTrainedConfig

from ..configuration import ModelingConfig
from ..native.granite.configuration_granite import GraniteConfig
from ..native.siglip.configuration_siglip import SiglipVisionConfig


class GraniteDoclingTextConfig(GraniteConfig):
    model_type = "granite_docling_text"
    vocab_size: int = 133800
    hidden_size: int = 1024
    intermediate_size: int = 2048
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    num_hidden_layers: int = 28
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-5
    pad_token_id: int = 100256
    bos_token_id: int = 100257
    eos_token_id: int = 100257
    tie_word_embeddings: bool = True
    attention_multiplier: float = 0.015625
    residual_multiplier: float = 0.263
    embedding_multiplier: float = 12.0
    logits_scaling: float = 4.0


class GraniteDoclingVisionConfig(SiglipVisionConfig):
    model_type = "granite_docling_vision"
    initializer_range: float = 0.02
    image_size: int = 512
    patch_size: int = 16
    out_hidden_size: int = 1024
    deepstack_visual_indexes: list[int] | None = None
    scale_factor: int = 4
    use_fine_route: bool = True
    vision_use_head: bool = False

    def __post_init__(self, **kwargs):
        if self.deepstack_visual_indexes is None:
            self.deepstack_visual_indexes = [3, 7, 10]
        super().__post_init__(**kwargs)


class GraniteDoclingConfig(ModelingConfig):
    model_type = "granite_docling"
    sub_configs_defaults = {"vision_config": GraniteDoclingVisionConfig, "text_config": GraniteDoclingTextConfig}
    text_config: dict | PreTrainedConfig | None = None
    vision_config: dict | PreTrainedConfig | None = None
    density_router_hidden_size: int | None = None
    density_router_loss_weight: float = 0.1
    density_router_threshold: float = 0.4
    image_token_id: int = 100337
    pad_token_id: int = 100256
    tie_word_embeddings: bool = True
    use_cache: bool = True
