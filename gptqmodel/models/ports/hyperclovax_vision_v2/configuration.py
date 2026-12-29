# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..decoder_variants.configuration import HyperCLOVAXConfig
from ..native.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
from ..runtime import ConfigBase, SubConfigSpec


class HyperCLOVAXVisionV2Config(ModelingConfig):
    model_type = "hyperclovax_vision_v2"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(config_class=HyperCLOVAXConfig, model_type="hyperclovax"),
        "vision_config": SubConfigSpec(config_class=Qwen2_5_VLVisionConfig, model_type="qwen2_5_vl_vision"),
    }

    text_config: dict | ConfigBase | None = None
    vision_config: dict | ConfigBase | None = None
    vision_projector_type: str = "linear"
    image_token_id: int = 128060
    video_token_id: int = 128061
    tie_word_embeddings: bool | None = None

    def __post_init__(self, **kwargs):
        if isinstance(self.vision_config, dict) and self.vision_config.get("model_type") == "qwen2_5_vl":
            self.vision_config = {**self.vision_config, "model_type": "qwen2_5_vl_vision"}
        super().__post_init__(**kwargs)
        if self.vision_projector_type != "linear":
            raise ValueError("HyperCLOVAX Vision V2 requires the released linear vision projector")
        if self.tie_word_embeddings is None:
            self.tie_word_embeddings = self.text_config.tie_word_embeddings
