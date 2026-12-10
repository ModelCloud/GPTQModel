# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from transformers import PreTrainedConfig

from ..configuration import ModelingConfig
from ..native.qwen3.configuration_qwen3 import Qwen3Config


class LlavaOnevision15VisionConfig(ModelingConfig):
    model_type = "llava_onevision1_5_vision"
    attribute_map = {"num_attention_heads": "num_heads", "num_hidden_layers": "depth"}
    depth: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 14
    spatial_merge_size: int = 2
    out_hidden_size: int = 4096
    layer_norm_eps: float = 1e-5
    hidden_act: str = "gelu"
    initializer_range: float = 0.02
    initializer_factor: float = 1.0
    rope_parameters: dict | None = None

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "axial", "rope_theta": 10000.0}
        super().__post_init__(**kwargs)


class LlavaOnevision15Config(ModelingConfig):
    model_type = "llava_onevision1_5"
    sub_configs_defaults = {"vision_config": LlavaOnevision15VisionConfig, "text_config": Qwen3Config}
    vision_config: dict | PreTrainedConfig | None = None
    text_config: dict | PreTrainedConfig | None = None
    image_token_id: int = 151655
    video_token_id: int = 151656
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        # Released OneVision checkpoints describe the visual backbone as rice_vit.
        # Its canonical model type selects the visual checkpoint key conversions.
        if isinstance(self.vision_config, dict) and self.vision_config.get("model_type") == "rice_vit":
            self.vision_config = {**self.vision_config, "model_type": LlavaOnevision15VisionConfig.model_type}
        super().__post_init__(**kwargs)
